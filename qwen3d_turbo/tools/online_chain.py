"""The whole online-masking chain with the models loaded once: the three steps (ground_once.py,
sam_guided_grounding.py, track_mask.py, with their defaults) for one or more questions on one recorded sequence.

    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 <sam env>/bin/python -I tools/online_chain.py SEQUENCE --weights qwen3d_3b.pth \
        --qwen-python <qwen3d env>/bin/python --qwen-hf-home <HF home holding Qwen2.5-VL-3B> --out OUT \
        --ask 770 "the desk organizer" [--ask N QUERY ...] [--steps S] [--parallel]   # --parallel on two GPUs: CUDA_VISIBLE_DEVICES=0,1

This process (SAM env) runs SAM 3, the combination and EdgeTAM; Qwen-3D runs in a worker in the Qwen-3D env (this file again,
started by it), on the same GPU by default; with --parallel on the second visible GPU if two are visible. Once per run: the models, the
sequence, which vertices each frame sees and the mesh segments. Per question, by default in the chain's order: Qwen-3D's
top 5 on its own views (ground_once.py's default: every 20th frame up to the question, at most 450), then SAM 3 in the same views and the combination, then EdgeTAM from SAM 3's outline on the
question's frame, for --steps frames (default: to the last one). --parallel (off by default) starts SAM 3 at the same time
as Qwen-3D: SAM 3 waits for Qwen-3D's target words (spaCy, milliseconds) only before its detections, and for the top 5
only before the combination's choice. The results are the same bits either way; the first mask comes sooner when two GPUs are visible.
A query is a bare name when sam_guided_grounding.bare(query, target words) holds: SAM 3's prompt is then the query (step
2's --text "the <noun>"), else the target words (a sentence's --text).

Writes OUT/<k>/ for question k = 0, 1, ...: top5_masks.npy, top5_scores.npy, target.txt (as ground_once.py), mask.npy
(as sam_guided_grounding.py), masks.jsonl (as track_mask.py; no overlay video), and prints a JSON line per question: branch,
start mask, ms from the question to Qwen-3D's top 5, to the combined mask and to the first tracked mask. The views' frames and the
question's frame are read before the clock starts, as a live server holds its recent frames.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS), str(TOOLS.parent)]  # tools/ first: a site-packages "tools" would shadow it
from online_display import first_seen, show, vertex_map  # noqa: E402
from sam_guided_grounding import bare, detections, geometries, ground, segments_of  # noqa: E402
from sequence_io import VIEW_H, VIEW_W, load_sequence, prefetch, read_depth, read_frame, to_view, view_frames  # noqa: E402

WORKER = [str(Path(__file__).resolve()), '--worker']  # the Qwen-3D side: this file in the Qwen-3D env


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class QwenScene:
    """ground_once.py's reading of the sequence, once per run, and its model input per question."""

    def __init__(self, sequence, npz):
        self.seq = seq = load_sequence(Path(sequence))
        n = len(seq['poses'])
        coords = torch.from_numpy(seq['coords']).cuda()
        self.first = first_seen(coords, prefetch(lambda i: (i, *(torch.from_numpy(x).cuda() for x in (read_depth(seq, i), seq['K'][i], seq['poses'][i]))),
                                                 list(range(n))))
        # what the SAM side reads (its env has no plyfile): sequence.npz of ground_once.py and the mesh faces
        np.savez(npz, **{k: seq[k] for k in ('rgb', 'depth', 'scale', 'K', 'poses', 'coords', 'faces') if k in seq})

    def read(self, frames):
        return [read_frame(self.seq, i) for i in frames]

    def inputs(self, g, frames, raw):
        """OnlineGrounder.build's arguments but the query, the indices of the points (seen by frames 0..g), the vertex count."""
        seq = self.seq
        views = [to_view(rgb, depth, seq['K'][i]) for (rgb, depth), i in zip(raw, frames)]
        points = np.nonzero(self.first <= g)[0]
        images = [torch.from_numpy(np.asarray(Image.fromarray(crop).resize((VIEW_W, VIEW_H), Image.Resampling.BILINEAR)).transpose(2, 0, 1).copy())
                  for crop, _, _ in views]
        poses = [torch.from_numpy(seq['poses'][i]) for i in frames]
        return (images, [d for _, d, _ in views], poses, [torch.from_numpy(K) for _, _, K in views],
                torch.from_numpy(seq['coords'][points]), torch.from_numpy(seq['color'][points])), points, len(self.first)


class SamScene:
    """The SAM side of the sequence: the views as sam_guided_grounding.py reads ground_once.py's bundle, the mesh segments
    it snaps to, and the frames of track_mask.py."""

    def __init__(self, sequence, npz):
        self.seq = seq = dict(np.load(npz))
        assert 'faces' in seq, 'B snaps to mesh segments: the mesh needs faces'
        faces = seq['faces'].astype(np.int64)
        if faces.shape[1] == 4:  # quads (the Replica meshes): two triangles each, as sam_guided_grounding.py
            faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
        self.segments = segments_of(None, seq['coords'], faces)
        self.coords = torch.from_numpy(seq['coords']).float().cuda()
        self.n = len(seq['poses'])

    def read(self, frames):
        return [read_frame(self.seq, i) for i in frames]

    def views(self, frames, raw):
        out = []
        for (rgb, depth), i in zip(raw, frames):
            crop, _, K = to_view(rgb, depth, self.seq['K'][i])
            x0 = (depth.shape[1] - crop.shape[1]) // 2  # the bundle's full-resolution depth crop and K (ground_once.py)
            K = torch.from_numpy(K * np.array([[crop.shape[1] / VIEW_W], [crop.shape[0] / VIEW_H], [1]], np.float32))
            out.append({'image': crop, 'depth': torch.from_numpy(np.ascontiguousarray(depth[:, x0:x0 + crop.shape[1]])).float().cuda(),
                        'intrinsic': K.float().cuda(), 'pose': torch.from_numpy(self.seq['poses'][i]).float().cuda()})
        return out

    def start(self, g):
        """Depth, K and pose of frame g on the GPU, as track_mask.py reads them."""
        return [torch.from_numpy(np.asarray(x)).cuda() for x in (read_depth(self.seq, g), self.seq['K'][g], self.seq['poses'][g])]

    def frames(self, g, end):
        """RGB frames g .. end - 1, read ahead."""
        return prefetch(lambda p: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), list(self.seq['rgb'][g:end]))


def qwen_worker(weights, out):
    """The Qwen-3D side (Qwen-3D env): ground_once.py's steps on requests, one JSON line each way."""
    answers = os.fdopen(os.dup(1), 'w', buffering=1)  # answers only; the model's logs go to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    say = lambda **d: answers.write(json.dumps(d) + '\n')  # noqa: E731
    from online_grounding import OnlineGrounder, target_spans
    # the model first: its deterministic switch (on by default) must come before the first matmul (first_seen)
    grounder = OnlineGrounder(TOOLS.parent / 'qwen3d/configs/qwen_3d.yaml', Path(weights), Path(out))
    say(ready=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req['op'] == 'scene':
            scene = QwenScene(req['sequence'], req['npz'])
            say(n=len(scene.seq['poses']))
        elif req['op'] == 'frames':  # read before the question's clock
            frames = view_frames(req['frame'])
            raw = scene.read(frames)
            say(frames=frames.tolist())
        else:  # ground
            query, out = req['query'], Path(req['out'])
            target = ' '.join(query[b:e] for b, e in target_spans(query))
            say(target=target)
            inputs, points, n = scene.inputs(req['frame'], frames, raw)
            batch, _ = grounder.build(*inputs, [query])
            prepared, _ = grounder.prepare(batch)
            masks, scores, _ = grounder.query(prepared, 0, k=5)
            del batch, prepared
            full = np.zeros((len(masks), n), bool)
            full[:, points] = masks.numpy()
            np.save(out / 'top5_masks.npy', full)
            np.save(out / 'top5_scores.npy', scores.numpy())
            (out / 'target.txt').write_text(target + '\n')
            say(t=time.perf_counter())


class Worker:
    def __init__(self, python, weights, out, hf_home, parallel):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=worker_gpu(parallel), **({'HF_HOME': str(hf_home)} if hf_home else {}))
        self.p = subprocess.Popen([str(python), '-I', *WORKER, str(weights), str(out)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, env=env)

    def send(self, **req):
        self.p.stdin.write(json.dumps(req) + '\n')
        self.p.stdin.flush()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError('the Qwen-3D worker stopped: see its log above')
        return json.loads(line)

    def call(self, **req):
        self.send(**req)
        return self.read()

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def worker_gpu(parallel):
    """The Qwen-3D side's GPU: the one this process uses; with --parallel the second visible one if two are visible."""
    visible = (os.environ.get('CUDA_VISIBLE_DEVICES') or ','.join(map(str, range(torch.cuda.device_count())))).split(',')
    return visible[1] if parallel and len(visible) > 1 else visible[0]


def answer(worker, sam, tracker, scene, g, query, out, end, parallel):
    """One question on frame g through the chain; the JSON record printed for it."""
    from pycocotools import mask as mask_util
    from track_mask import sam3_start, track

    out.mkdir(parents=True, exist_ok=True)
    frames = worker.call(op='frames', frame=g)['frames']
    raw = scene.read(frames)
    depth, K, pose = scene.start(g)
    stream = scene.frames(g, end)
    first = next(stream)
    t0 = now()
    worker.send(op='ground', frame=g, query=query, out=str(out))
    if not parallel:  # the chain's order: Qwen-3D's step ends before SAM 3's starts
        target, top5 = worker.read()['target'], worker.read()
    views = scene.views(frames, raw)
    geo = geometries(scene.coords, views)
    states = [sam.embed(v['image']) for v in views]
    if parallel:
        target = worker.read()['target']
    found = detections(sam, states, geo, (query if bare(query, target) else target).removeprefix('the '))
    if parallel:
        top5 = worker.read()
    proposals = torch.from_numpy(np.load(out / 'top5_masks.npy')).bool().cuda()
    mask, branch = ground(found, torch.stack([x[2] for x in geo]), scene.coords, proposals, np.load(out / 'top5_scores.npy'),
                          scene.segments, sentence=query, span=target)
    t_b = now()
    start, how = sam3_start(sam, first, depth, K, pose, scene.coords, mask, target.removeprefix('the '))
    if start is None:
        start = show(mask.cpu().numpy(), vertex_map(scene.coords, depth, K, pose))
    t_first, steps = None, []
    with open(out / 'masks.jsonl', 'w') as log:
        for k, (_, tracked, ms) in enumerate(track(itertools.chain([first], stream), start, tracker)):
            if k == 1:
                t_first = time.perf_counter()
            rle = mask_util.encode(np.asfortranarray(tracked.mask.astype(np.uint8)))
            rle['counts'] = rle['counts'].decode()
            log.write(json.dumps({'frame': g + k, 'rle': rle, 'score': None if k == 0 else tracked.score,
                                  'present': bool(tracked.present), 'ms': round(ms, 3)}) + '\n')
            steps += [ms] if k else []
    np.save(out / 'mask.npy', mask.cpu().numpy())
    since = lambda t: None if t is None else round((t - t0) * 1000, 1)  # noqa: E731
    return {'frame': g, 'query': query, 'target': target, 'branch': branch, 'start': how, 'detections': len(found),
            'vertices': int(mask.sum()), 'ms': {'top5': since(top5['t']), 'b': since(t_b), 'first_mask': since(t_first),
                                                'step_median': float(np.median(steps)) if steps else None}}


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sequence', type=Path, help='Replica (NICE-SLAM) or raw ARKitScenes scene directory, as ground_once.py')
    parser.add_argument('--ask', nargs=2, action='append', required=True, metavar=('FRAME', 'QUERY'),
                        help='a question: the frame it is asked on and "the <noun>" or a referring sentence; repeat for more')
    parser.add_argument('--weights', type=Path, required=True, help='Qwen-3D checkpoint')
    parser.add_argument('--qwen-python', type=Path, required=True, help="python of the Qwen-3D env")
    parser.add_argument('--qwen-hf-home', type=Path, help='HF_HOME holding Qwen2.5-VL-3B, for the Qwen-3D side (default: this one)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, help='frames tracked after each question (default: to the last frame)')
    parser.add_argument('--parallel', action='store_true',
                        help='run SAM 3 beside Qwen-3D instead of after it (off by default): the same results, sooner on two GPUs '
                             '(Qwen-3D then takes the second visible GPU; without --parallel both use the first)')
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    from sam_guided_grounding import Sam3Text
    from track_edgetam import Tracker

    args.out.mkdir(parents=True, exist_ok=True)
    worker = Worker(args.qwen_python, args.weights, args.out, args.qwen_hf_home, args.parallel)
    try:
        sam, tracker = Sam3Text(), Tracker()  # while the worker loads Qwen-3D
        worker.read()
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / 'sequence.npz'
            worker.call(op='scene', sequence=str(args.sequence), npz=str(npz))
            scene = SamScene(args.sequence, npz)
        for k, (g, query) in enumerate(args.ask):
            g = int(g)
            end = scene.n if args.steps is None else min(scene.n, g + args.steps + 1)
            record = answer(worker, sam, tracker, scene, g, query, args.out / str(k), end, args.parallel)
            print(json.dumps({'question': k, **record}), flush=True)
    finally:
        worker.close()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        qwen_worker(*sys.argv[2:])
    else:
        main()
