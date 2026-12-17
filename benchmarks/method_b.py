"""SpatialLive's answer for each recorded sentence of a static benchmark: SAM 3 on exactly the views Qwen-3D used for it,
then the combination with Qwen-3D's top 5 (tools/sam_guided_grounding.ground), over all mesh vertices.

    python method_b.py DATA TOP5 OUT [--scenes a,b,...] [--target-words spacy]       (SAM 3 environment, one GPU)

DATA: the data root (common.py); TOP5: the output of qwen3d_top5.sh. Views: the prepared 640 x 480 frames (colour JPEG,
depth / 1000 with depth > 15 m set to 0, K of intrinsic/<i>.txt, camera-to-world pose of pose/<i>.txt). Points: the scene's
points (= the mesh vertices; checked); the top 5, recorded on Qwen-3D's KNN subset, are placed on it, False elsewhere.
Segments: segment_mesh of the mesh the database points to, as 0..S-1, cached in OUT/segments/. SAM 3's prompt follows
the tool: the sentence if bare(sentence, target words), else the target words, without a leading 'the '. Target words:
the annotation's that Qwen-3D scored with (default), or with --target-words spacy spaCy's, as in the app (the top 5 of
qwen3d_top5.sh with WORDS=spacy, which records them). One SAM 3 pass
per scene: each view embedded once, each prompt it needs detected once. If the combination runs out of GPU memory it is
tried once more after freeing the cache, else the answer is empty (branch 'oom'). Writes OUT/<scene>.npz (j<json_index>:
vertex indices of the answer), OUT/rows_<scene>.jsonl (prompt, branch, detections per sentence), OUT/scene_<scene>.json.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from sam_guided_grounding import Sam3Text, bare, geometries, ground, lift, segment_mesh  # noqa: E402

IGNORE_DEPTH_MAX = 15.0  # m, as Qwen-3D's loader


def run(sam, data, top5_dir, out, scene, words='target_words'):
    tick0 = time.perf_counter()
    R = common.top5(top5_dir, scene)
    keys = sorted(R)
    coords_np = common.points(data, scene)[:, :3].astype(np.float32)
    ply = common.read_ply(common.mesh_path(data, scene))
    v = ply['vertex']
    assert np.array_equal(np.column_stack([v['x'], v['y'], v['z']]).astype(np.float32), coords_np), 'points != mesh vertices'
    seg_file = out / 'segments' / f'{scene}.npy'
    if not seg_file.exists():
        seg_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(seg_file, np.unique(segment_mesh(coords_np, ply['faces']), return_inverse=True)[1].reshape(-1).astype(np.int32))
    segments = torch.from_numpy(np.load(seg_file)).long().cuda()
    coords = torch.from_numpy(coords_np).cuda()
    n_v = len(coords_np)
    prompt, need = {}, {}
    for j in keys:
        rec = R[j]
        target, sentence = ' '.join(rec[words]), rec['text_caption']
        prompt[j] = (sentence if bare(sentence, target) else target).removeprefix('the ')
        for fr in rec['frames']:
            need.setdefault(fr, set()).add(prompt[j])
    frames = sorted(need)
    pos_all = {fr: i for i, fr in enumerate(frames)}
    torch.cuda.reset_peak_memory_stats()
    tick = time.perf_counter()
    found, seen = {}, []  # prompt -> [(frame, detection order, score, vertex indices)]
    prep = common.frames_dir(data, scene)
    for fr in frames:
        rgb = np.asarray(Image.open(prep / 'color' / f'{fr}.jpg').convert('RGB'))
        depth = np.array(Image.open(prep / 'depth' / f'{fr}.png')).astype(np.float32) / 1000.0
        depth[depth > IGNORE_DEPTH_MAX] = 0.0
        K = np.loadtxt(prep / 'intrinsic' / f'{fr}.txt')[:3, :3].astype(np.float32)
        P = np.loadtxt(prep / 'pose' / f'{fr}.txt').astype(np.float32)
        geo = geometries(coords, [{'depth': torch.from_numpy(depth).cuda(), 'intrinsic': torch.from_numpy(K).cuda(), 'pose': torch.from_numpy(P).cuda()}])[0]
        seen.append(geo[2])
        state = sam.embed(rgb)
        for p in sorted(need[fr]):
            masks, scores = sam.detect(state, p)
            for d, (inside, score) in enumerate(zip(lift(masks, geo), scores.tolist())):
                if inside.any():
                    found.setdefault(p, []).append((fr, d, score, torch.nonzero(inside)[:, 0].int().cpu()))
        del state, geo
    seen = torch.stack(seen)
    sam_s = time.perf_counter() - tick
    idxs = {}
    masks_out, log = {}, []
    for j in keys:
        rec = R[j]
        views = rec['frames']
        pos = {fr: i for i, fr in enumerate(views)}
        seen_q = seen[[pos_all[fr] for fr in views]]
        dets = sorted((x for x in found.get(prompt[j], []) if x[0] in pos), key=lambda x: (pos[x[0]], x[1]))
        fq = None
        for _ in range(2):  # out of GPU memory: free the cache and try once more
            try:
                fq = []
                for fr, d, score, ids in dets:
                    m = torch.zeros(n_v, dtype=torch.bool, device='cuda')
                    m[ids.long().cuda()] = True
                    fq.append((pos[fr], score, m))
                break
            except torch.OutOfMemoryError:
                fq = None
                torch.cuda.empty_cache()
        if rec['idxs_md5'] not in idxs:
            idxs[rec['idxs_md5']] = common.subset(top5_dir, scene, rec['idxs_md5'])[0]
        sub = torch.from_numpy(idxs[rec['idxs_md5']]).cuda()
        top = torch.from_numpy(np.unpackbits(rec['top5_packed'], axis=1, count=rec['n_subset']).astype(bool)).cuda()
        props = torch.zeros((len(top), n_v), dtype=torch.bool, device='cuda')
        props[:, sub] = top
        t0 = time.perf_counter()
        torch.cuda.empty_cache()
        mask, branch = torch.zeros(n_v, dtype=torch.bool, device='cuda'), 'oom'
        for _ in range(2) if fq is not None else ():
            try:
                mask, branch = ground(fq, seen_q, coords, props, np.array(rec['top_score'], np.float32), segments,
                                      sentence=rec['text_caption'], span=' '.join(rec[words]))
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        torch.cuda.synchronize()
        masks_out[f'j{j}'] = torch.nonzero(mask)[:, 0].int().cpu().numpy()
        log.append({'json_index': j, 'scene': scene, 'prompt': prompt[j], 'views': len(views), 'detections': len(dets),
                    'branch': branch, 'b_vertices': int(mask.sum()), 'choose_ms': (time.perf_counter() - t0) * 1000})
        del fq, props, top
    np.savez_compressed(out / f'{scene}.npz', **masks_out)
    with open(out / f'rows_{scene}.jsonl', 'w') as f:
        f.write(''.join(json.dumps(x) + '\n' for x in log))
    summary = {'scene': scene, 'queries': len(keys), 'views_union': len(frames), 'prompts': len(set(prompt.values())),
               'detections': sum(len(x) for x in found.values()), 'sam_s': sam_s, 'total_s': time.perf_counter() - tick0,
               'peak_gb': torch.cuda.max_memory_allocated() / 1e9, 'gpu': torch.cuda.get_device_name()}
    (out / f'scene_{scene}.json').write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', type=Path)
    ap.add_argument('top5', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--scenes', default='', help='comma list (default: every scene in TOP5)')
    ap.add_argument('--target-words', choices=('annotation', 'spacy'), default='annotation')
    a = ap.parse_args()
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # before CUDA starts: less fragmentation
    torch.backends.cudnn.benchmark = False
    a.out.mkdir(parents=True, exist_ok=True)
    scenes = a.scenes.split(',') if a.scenes else sorted({r['scene'] for r in common.top5(a.top5).values()})
    sam = Sam3Text()
    for scene in scenes:
        run(sam, a.data, a.top5, a.out, scene, 'spacy_words' if a.target_words == 'spacy' else 'target_words')


if __name__ == '__main__':
    main()
