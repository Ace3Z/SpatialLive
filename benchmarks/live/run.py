"""The live benchmark on one walk: SpatialLive answers the walk's questions (questions.py) as a headset would see it, then
tracks the object on every frame of the question's window.

    python run.py WALK QUESTIONS OUT --weights qwen3d_3b.pth --qwen-python <qwen3d env>/bin/python [--qwen-hf-home DIR]
                  [--qwen-stream]                                  (SAM 3 environment, one GPU)

On a question's frame g (questions asked on one frame share it): Qwen-3D's top 5 (qwen_worker.py in the qwen3d
environment, on the same GPU; points: the mesh vertices first seen by frame g; views: tools/sequence_io.view_frames(g, 15),
i.e. every 30th iPhone frame up to g, at most 450), SAM 3 on the same views (prompt: the question if
sam_guided_grounding.bare(question, target words), else the target words, without a leading 'the '), the combination
(sam_guided_grounding.ground), then EdgeTAM (tools/track_edgetam.py) from SAM 3's detection on frame g that matches the 3D
answer (track_mask.sam3_start; no detection: the 3D answer drawn on frame g). SAM 3, the combination and the start mask
see only the geometry seen by frame g, as Qwen-3D does: the vertices first seen by frame g, the faces among them and that
sub-mesh's own segments (segment_mesh, made before the clock, as export_gt.py makes the whole mesh's).
Frame k arrives (k - g) / 30 s after the
question; the answer shown on it is the newest one ready by then (live/score.py). The grounding is charged its measured
time (Qwen-3D: views, build, prepare, query; SAM 3: vertex projection, embeddings, this prompt's detections, choice;
sam3_start), each tracker step its own; a tracker never runs ahead of the frames. One warm-up grounding and tracker run
first (thrown away). Tracker runs from the same start mask on the same frames are computed once.
If the combination runs out of GPU memory it is tried once more after freeing the cache, else the answer is empty ('oom').
Writes OUT/<qid>.pkl.gz (stream 'F', per answer: source frame, ready time, tracker ms, RLE mask), groundings.jsonl,
progress.log, qwen_worker.log.
--qwen-stream: also stream 'V', the Qwen-3D row of the paper: Qwen-3D's top-1 3D answer, ready after Qwen-3D's own measured
time, drawn on the newest arrived frame by one drawing worker (online_display.show, each drawing charged its time; each
new frame once, frames that arrive while it draws are skipped), no tracker.
"""
import argparse
import gzip
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_util

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import common  # noqa: E402
from walk import Walk  # noqa: E402
from online_display import show, vertex_map  # noqa: E402
from sam_guided_grounding import Sam3Text, bare, geometries, ground, lift, segment_mesh  # noqa: E402
from sequence_io import prefetch, view_frames  # noqa: E402
from track_edgetam import Tracker  # noqa: E402
from track_mask import sam3_start  # noqa: E402

STRIDE = 15  # walk frames between Qwen-3D's prepared frames (every 30th iPhone frame; the walk keeps every 2nd)


def sync_ms(tick):
    torch.cuda.synchronize()
    return (time.perf_counter() - tick) * 1000


def rle(m):
    r = mask_util.encode(np.asfortranarray(m.astype(np.uint8)))
    return r['counts'].decode() if isinstance(r['counts'], bytes) else r['counts']


class Qwen:
    """Client of the resident Qwen-3D worker."""

    def __init__(self, python, weights, hf_home, log):
        env = dict(os.environ, **({'HF_HOME': str(hf_home)} if hf_home else {}))
        self.p = subprocess.Popen([str(python), '-I', str(HERE / 'qwen_worker.py'), str(Path(weights).resolve())], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=open(log, 'a'), text=True, env=env, cwd=str(common.REPO))
        self.ready = self._read()

    def _read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError('the Qwen-3D worker stopped (see qwen_worker.log)')
        return json.loads(line)

    def ground(self, **req):
        self.p.stdin.write(json.dumps(req) + '\n')
        self.p.stdin.flush()
        return self._read()

    def close(self):
        try:
            self.p.stdin.write(json.dumps({'op': 'quit'}) + '\n')
            self.p.stdin.flush()
            self.p.wait(60)
        except Exception:  # noqa: BLE001
            self.p.kill()


class Context:
    """Models, the walk and the log of one run."""

    def __init__(self, walk, out, args):
        self.walk, self.out = walk, out
        self.log = open(out / 'progress.log', 'a')
        self.qwen = Qwen(args.qwen_python, args.weights, args.qwen_hf_home, out / 'qwen_worker.log')
        self.sam = Sam3Text()
        self.tracker = Tracker()
        self.K = torch.from_numpy(walk.K).cuda()
        m = walk.mesh()
        self.mesh = {'coords': torch.from_numpy(m['coords']).float().cuda(), 'n': len(m['coords'])}
        self.seen_from = m['coords'], m['faces'], m['first_seen']
        self.scratch = out / 'scratch'
        self.scratch.mkdir(exist_ok=True)
        self.note(f'ready: qwen {self.qwen.ready}, gpu {torch.cuda.get_device_name()}')

    def note(self, msg):
        self.log.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}\n')
        self.log.flush()

    def draw(self, mask3d, k):
        """(bool h x w, ms): the vertices of mask3d that frame k shows."""
        depth = torch.from_numpy(self.walk.depth(k)).cuda()
        torch.cuda.synchronize()
        tick = time.perf_counter()
        out = show(mask3d, vertex_map(self.mesh['coords'], depth, self.K[k], torch.from_numpy(self.walk.poses[k]).cuda()))
        return out, sync_ms(tick)


def detect_views(sam, vs, geo, prompts):
    """SAM 3 on every view, view by view: {prompt: [(view, score, vertex indices on the CPU)]}, embed ms, {prompt: ms}."""
    embed_ms, det_ms, found = 0.0, {p: 0.0 for p in prompts}, {p: [] for p in prompts}
    for f, (v, gm) in enumerate(zip(vs, geo)):
        tick = time.perf_counter()
        state = sam.embed(v['image'])
        embed_ms += sync_ms(tick)
        for p in prompts:
            tick = time.perf_counter()
            masks, scores = sam.detect(state, p)
            for inside, score in zip(lift(masks, gm), scores.tolist()):
                if inside.any():
                    found[p].append((f, score, torch.nonzero(inside)[:, 0].int().cpu()))
            det_ms[p] += sync_ms(tick)
        del state
    return found, embed_ms, det_ms


def seen_mesh(ctx, g):
    """The mesh as seen by frame g: the vertices first seen by g (indices into the whole mesh, on the GPU), their coordinates and
    the segments of the sub-mesh they span with the faces among them (segment_mesh, as export_gt.py segments the whole mesh)."""
    coords, faces, first = ctx.seen_from
    keep = first <= g
    remap = np.full(len(keep), -1, np.int64)
    remap[np.nonzero(keep)[0]] = np.arange(int(keep.sum()))
    seg = np.unique(segment_mesh(coords[keep], remap[faces[keep[faces].all(1)]]), return_inverse=True)[1].reshape(-1)
    idx = torch.from_numpy(np.nonzero(keep)[0]).long().cuda()
    return idx, ctx.mesh['coords'][idx], torch.from_numpy(seg.astype(np.int64)).cuda()


def ground_frame(ctx, g, texts, glog, tag=None):
    """{text: grounding} for the questions asked on frame g."""
    walk, m = ctx.walk, ctx.mesh
    idx, coords, segs = seen_mesh(ctx, g)  # before the clock, as the whole mesh's segments were made ahead
    views = [int(i) for i in view_frames(g, STRIDE)]
    npz = ctx.scratch / f'g{g}.npz'
    q = ctx.qwen.ground(walk=str(walk.dir), frame=int(g), views=views, queries=texts, out=str(npz))
    saved = np.load(npz)
    raw = [(walk.rgb(k), walk.depth(k), walk.K[k], walk.poses[k]) for k in views]  # read before the clock
    q_rgb, q_depth = walk.rgb(g), torch.from_numpy(walk.depth(g)).cuda()
    prompts = {text: (text if bare(text, q['targets'][k]) else q['targets'][k]).removeprefix('the ') for k, text in enumerate(texts)}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    tick = time.perf_counter()
    vs = [{'image': c, 'depth': torch.from_numpy(d).cuda(), 'intrinsic': torch.from_numpy(K).cuda(), 'pose': torch.from_numpy(P).cuda()}
          for c, d, K, P in raw]
    geo = geometries(coords, vs)
    seen = torch.stack([x[2] for x in geo])
    geo_ms = sync_ms(tick)
    found, embed_ms, det_ms = detect_views(ctx.sam, vs, geo, sorted(set(prompts.values())))
    out = {}
    for k, text in enumerate(texts):
        target, p = q['targets'][k], prompts[text]
        props = torch.from_numpy(np.unpackbits(saved[f'masks_{k}'], axis=1, count=m['n']).astype(bool)).cuda()[:, idx]
        scores = saved[f'scores_{k}']
        qwen_ms = q['prep_ms'] + q['build_ms'] + q['prepare_ms'] + q['query_ms'][k]
        fq = []
        for f, score, ids in found[p]:
            mm = torch.zeros(len(coords), dtype=torch.bool, device='cuda')
            mm[ids.long().cuda()] = True
            fq.append((f, score, mm))
        torch.cuda.empty_cache()  # the combination can need tens of GB at 450 views; the Qwen-3D worker shares the GPU
        tick = time.perf_counter()
        b, branch = torch.zeros(len(coords), dtype=torch.bool, device='cuda'), 'oom'
        for _ in range(2):
            try:
                b, branch = ground(fq, seen, coords, props, scores, segs, sentence=text, span=target)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        choose_ms = sync_ms(tick)
        lat_b = (qwen_ms + geo_ms + embed_ms + det_ms[p] + choose_ms) / 1000
        tick = time.perf_counter()
        start2d, how = sam3_start(ctx.sam, q_rgb, q_depth, ctx.K[g], torch.from_numpy(walk.poses[g]).cuda(), coords, b, target)
        f1_ms = sync_ms(tick)
        b = torch.zeros(m['n'], dtype=torch.bool, device='cuda').index_put_((idx,), b)  # back on the whole mesh
        out[text] = {'b': b.cpu().numpy(), 'branch': branch, 'prompt': p, 'start2d': start2d, 'start': how,
                     'lat_b': lat_b, 'lat': lat_b + f1_ms / 1000, 'views': len(views), 'lat_qwen': qwen_ms / 1000,
                     'qwen': np.unpackbits(saved[f'masks_{k}'][0], count=m['n']).astype(bool)}  # on the whole mesh
        glog.write(json.dumps({'tag': tag, 'frame': g, 'text': text, 'target': target, 'prompt': p, 'branch': branch, 'start': how,
                               'views': len(views), 'points': q['points'], 'detections': len(fq), 'b_vertices': int(b.sum()),
                               'qwen_vertices': int(props[0].sum()), 'lat_b': lat_b, 'lat': out[text]['lat'],
                               'ms': {'qwen_prep': q['prep_ms'], 'qwen_build': q['build_ms'], 'qwen_prepare': q['prepare_ms'],
                                      'qwen_query': q['query_ms'][k], 'sam_geometry': geo_ms, 'sam_embed': embed_ms,
                                      'sam_detect': det_ms[p], 'choose': choose_ms, 'start': f1_ms},
                               'qwen_peak_gb': q.get('peak_gb'), 'sam_peak_gb': torch.cuda.max_memory_allocated() / 1e9,
                               'gpu': torch.cuda.get_device_name()}) + '\n')
        del fq
    glog.flush()
    npz.unlink()
    del geo, seen, vs
    torch.cuda.empty_cache()
    ctx.note(f'grounded frame {g} ({len(texts)} texts, {len(views)} views)')
    return out


def track(ctx, start, mask, last):
    """EdgeTAM from frame `start` (the start mask) to `last`: (frames, ms per step, RLE masks)."""
    frames = prefetch(ctx.walk.rgb, list(range(start, last + 1)))
    first = next(frames)
    torch.cuda.synchronize()
    tick = time.perf_counter()
    ctx.tracker.start(first, {1: mask})
    ks, mss, rles = [start], [sync_ms(tick)], [rle(mask)]
    for k, rgb in enumerate(frames, start + 1):
        tick = time.perf_counter()
        a = ctx.tracker.step(rgb)[1]
        mss.append((time.perf_counter() - tick) * 1000)
        ks.append(k)
        rles.append(rle(a.mask))
    ctx.note(f'tracked {start}..{last} ({np.median(mss[1:]) if len(mss) > 1 else 0:.1f} ms median step)')
    return ks, mss, rles


def stream(walk, run, q, ready):
    """A tracker started when its start mask is ready, then stepping frames as they arrive (never ahead of them)."""
    ks, mss, rles = run
    out, done = [], ready
    for i, (k, ms) in enumerate(zip(ks, mss)):
        done = (done if i == 0 else max(walk.t(k, q), done)) + ms / 1000
        out.append(done)
    return {'src': np.array(ks, np.int32), 'ready': np.array(out), 'ms': np.array(mss, np.float32), 'rle': rles}


def projection(ctx, mask3d, ready, q, end):
    """A 3D answer ready `ready` s after the question, drawn by one worker on the newest arrived frame whenever it is idle."""
    ks, readys, mss, rles, t = [], [], [], [], ready
    while True:
        k = min(end, ctx.walk.newest(q, t))
        if not ks or k != ks[-1]:
            m, ms = ctx.draw(mask3d, k)
            t += ms / 1000
            ks.append(k), readys.append(t), mss.append(ms), rles.append(rle(m))
        elif k == end:
            return {'src': np.array(ks, np.int32), 'ready': np.array(readys), 'ms': np.array(mss, np.float32), 'rle': rles}
        else:
            t = max(t, ctx.walk.t(k + 1, q))


def answer(ctx, qu, G, runs, qwen_stream=False):
    q, end = qu['frame'], qu['end']
    r = G[qu['text']]
    if r['start2d'] is not None:
        m0, ready = r['start2d'], r['lat']
    else:  # no detection: the 3D answer drawn on the question's frame
        m0, ms = ctx.draw(r['b'], q)
        ready = r['lat'] + ms / 1000
    if not m0.any():
        st = {'src': np.zeros(0, np.int32), 'ready': np.zeros(0), 'ms': np.zeros(0, np.float32), 'rle': []}
    else:
        key = (q, end, m0.shape, hashlib.sha256(m0.tobytes()).hexdigest())
        if key not in runs:
            runs[key] = track(ctx, q, m0, end)
        st = stream(ctx.walk, runs[key], q, ready)
    info = {'branch': r['branch'], 'start': r['start'], 'start_px': int(m0.sum()), 'lat': r['lat'], 'lat_b': r['lat_b'],
            'views': r['views'], 'prompt': r['prompt']}
    extra, streams = {'grounding_s': {'F': r['lat']}, 'info': {'F': info}}, {'F': st}
    if qwen_stream:
        streams['V'] = projection(ctx, r['qwen'], r['lat_qwen'], q, end)
        extra['grounding_s']['V'], extra['info']['V'] = r['lat_qwen'], {'lat': r['lat_qwen'], 'views': r['views']}
    with gzip.open(ctx.out / f"{qu['qid']}.pkl.gz", 'wb') as fh:
        pickle.dump({'qid': qu['qid'], 'q': q, 'end': end, 'extra': extra, 'streams': streams}, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('walk', type=Path)
    ap.add_argument('questions', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--weights', type=Path, required=True, help='Qwen-3D checkpoint')
    ap.add_argument('--qwen-python', type=Path, required=True, help='python of the qwen3d environment')
    ap.add_argument('--qwen-hf-home', type=Path, help='HF_HOME holding Qwen2.5-VL-3B for the Qwen-3D side (default: this one)')
    ap.add_argument('--qwen-stream', action='store_true', help="also stream 'V': Qwen-3D's answer projected on each frame")
    a = ap.parse_args()
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # before CUDA starts (also the worker's)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False
    walk = Walk(a.walk)
    qs = [x for x in json.loads(a.questions.read_text()) if x['seq'] == walk.dir.name]
    ctx = Context(walk, a.out, a)
    runs = {}
    try:
        g0 = min(x['frame'] for x in qs)
        box = np.zeros(walk.depth(g0).shape, bool)
        h, w = box.shape
        box[h // 3:2 * h // 3, w // 3:2 * w // 3] = True
        ctx.note(f'warm-up tracker step median {np.median(track(ctx, g0, box, min(walk.n - 1, g0 + 30))[1][1:]):.1f} ms')
        with open(a.out / 'groundings.jsonl', 'a') as glog:
            ground_frame(ctx, g0, ['the warm-up object'], glog, tag='warmup')  # first calls are slow: thrown away
            for t in sorted({x['frame'] for x in qs}):
                group = [x for x in qs if x['frame'] == t and not (a.out / f"{x['qid']}.pkl.gz").exists()]
                if group:
                    G = ground_frame(ctx, t, list(dict.fromkeys(x['text'] for x in group)), glog)
                    for qu in group:
                        answer(ctx, qu, G, runs, a.qwen_stream)
                    ctx.note(f'done frame {t} ({len(group)} questions)')
    finally:
        ctx.qwen.close()
    (a.out / 'DONE').touch()


if __name__ == '__main__':
    main()
