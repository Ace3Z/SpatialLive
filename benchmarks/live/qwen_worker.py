"""The Qwen-3D side of run.py (qwen3d environment, the same GPU): tools/online_grounding.OnlineGrounder with the model
loaded once. One JSON request per stdin line, one JSON answer per stdout line; {"op": "quit"} ends it.

Request: {"walk", "frame": g, "views": [frame indices], "queries": [text, ...], "out": path.npz}. Points: the walk's mesh
vertices first seen by frame g; views: the frames as tools/sequence_io.to_view makes them (448 x 336, K to match).
Answer: {"prep_ms", "build_ms", "prepare_ms", "query_ms": [...], "targets": [...], "points", "peak_gb"}; out.npz holds per
query i masks_i (packbits over all vertices, top 5, row 0 = Qwen-3D's answer) and scores_i. Times are CUDA-synchronised;
frames and mesh are read before the clock, the views' crops and resizes are timed (prep_ms).
usage: qwen_worker.py WEIGHTS   (started by run.py)
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import common  # noqa: E402
from walk import Walk  # noqa: E402


def main():
    proto = os.fdopen(os.dup(1), 'w', buffering=1)  # answers only; everything else printed goes to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    from online_grounding import OnlineGrounder, target_spans
    from sequence_io import VIEW_H, VIEW_W, to_view
    grounder = OnlineGrounder(common.REPO / 'qwen3d/configs/qwen_3d.yaml', Path(sys.argv[1]), Path(tempfile.mkdtemp()))
    print(json.dumps({'ready': True, 'gpu': torch.cuda.get_device_name()}), file=proto, flush=True)
    walks, meshes = {}, {}
    for line in sys.stdin:
        req = json.loads(line)
        if req.get('op') == 'quit':
            break
        walk = walks.setdefault(req['walk'], Walk(req['walk']))
        if req['walk'] not in meshes:
            meshes.clear()
            meshes[req['walk']] = walk.mesh()
        m = meshes[req['walk']]
        points = np.nonzero(m['first_seen'] <= req['frame'])[0]
        coords, color = torch.from_numpy(m['coords'][points]), torch.from_numpy(m['color'][points].astype(np.float32))
        raw = [(walk.rgb(k), walk.depth(k), walk.K[k], walk.poses[k]) for k in req['views']]
        torch.cuda.synchronize()
        tick = time.perf_counter()
        images, depths, Ks = [], [], []
        for rgb, depth, K0, _ in raw:
            crop, d, K = to_view(rgb, depth, K0)
            images.append(torch.from_numpy(np.asarray(Image.fromarray(crop).resize((VIEW_W, VIEW_H), Image.Resampling.BILINEAR)).transpose(2, 0, 1).copy()))
            depths.append(d)
            Ks.append(torch.from_numpy(K))
        poses = [torch.from_numpy(P) for _, _, _, P in raw]
        prep_ms = (time.perf_counter() - tick) * 1000
        batch, build_ms = grounder.build(images, depths, poses, Ks, coords, color, req['queries'])
        prepared, prepare_ms = grounder.prepare(batch)
        saved, query_ms, targets = {}, [], []
        for k, text in enumerate(req['queries']):
            masks, scores, ms = grounder.query(prepared, k, k=5)
            full = np.zeros((len(masks), len(m['coords'])), bool)
            full[:, points] = masks.numpy()
            saved[f'masks_{k}'] = np.packbits(full, axis=1)
            saved[f'scores_{k}'] = scores.numpy()
            query_ms.append(ms)
            targets.append(' '.join(text[b:e] for b, e in target_spans(text)))
        np.savez(req['out'], **saved)
        del prepared, batch
        torch.cuda.empty_cache()  # give the cached blocks back: the combination shares the GPU
        print(json.dumps({'prep_ms': prep_ms, 'build_ms': build_ms, 'prepare_ms': prepare_ms, 'query_ms': query_ms, 'targets': targets,
                          'points': int(len(points)), 'peak_gb': torch.cuda.max_memory_allocated() / 1e9}), file=proto, flush=True)


if __name__ == '__main__':
    main()
