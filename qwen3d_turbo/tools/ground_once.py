"""Ground "the <noun>" once with Qwen-3D on the frames seen up to the question: step 1 of the recommended pipeline.

    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_HOME=<Qwen-3D HF home> <Qwen-3D env>/bin/python -I tools/ground_once.py \
        SEQUENCE "the door" --frame N --weights qwen3d_3b.pth --out OUT

SEQUENCE as tools/sequence_io.py reads it (Replica rendered by NICE-SLAM, or a raw ARKitScenes scene); N is the frame the
question is asked on. The input: Qwen-3D's own views, every --stride-th frame up to N (0, 20, 40, ... <= N by default;
450 of them evenly spaced if there are more: Qwen-3D's test-time rule; --views qwen3d, the default) or 24 views spread
evenly over frames 0..N (--views all) and, as point set, the mesh vertices frames 0..N have seen (5 cm depth test: a stand-in for an online
reconstruction). Writes, over all mesh vertices (False on those not seen yet):
  OUT/top5_masks.npy, OUT/top5_scores.npy  Qwen-3D's 5 best proposals, row 0 = top-1, and their scores;
  OUT/inputs.pt     the same views at full resolution (4:3 centre crop of frame and depth, K to match), poses, the
                    mesh vertices and triangles: the --bundle of tools/sam_guided_grounding.py;
  OUT/sequence.npz  the sequence as read: FRAMES for tools/track_mask.py --vertex-mask;
  OUT/target.txt    the target words Qwen-3D grounds (online_grounding.target_spans), for tools/sam_guided_grounding.py
                    --target.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS), str(TOOLS.parent)]  # tools/ first: a site-packages "tools" would shadow it
from sequence_io import STRIDE, VIEW_H, VIEW_W, load_sequence, prefetch, read_depth, read_frame, to_view, view_frames  # noqa: E402
from online_display import first_seen  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sequence', type=Path, help='Replica (NICE-SLAM) or raw ARKitScenes scene directory')
    parser.add_argument('query', help='"the <noun>" or a referring sentence')
    parser.add_argument('--frame', type=int, required=True, help='index of the frame the question is asked on')
    parser.add_argument('--weights', required=True, type=Path, help='Qwen-3D checkpoint')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--views', choices=('qwen3d', 'all'), default='qwen3d',
                        help="qwen3d: Qwen-3D's rule, every --stride-th frame up to --frame, at most 450 (default); "
                             'all: 24 over frames 0..--frame')
    parser.add_argument('--stride', type=int, default=STRIDE,
                        help="Qwen-3D's preparation stride in frames of the sequence (default 20: ScanNet, Replica; ScanNet++ iPhone: 30)")
    args = parser.parse_args(argv)
    from online_grounding import OnlineGrounder, target_spans

    args.out.mkdir(parents=True, exist_ok=True)
    seq = load_sequence(args.sequence)
    n = len(seq['poses'])
    assert 0 <= args.frame < n, f'--frame {args.frame}: the sequence has {n} frames'
    # the model first: its deterministic switch (on by default) must come before the first matmul (first_seen)
    grounder = OnlineGrounder(TOOLS.parent / 'qwen3d/configs/qwen_3d.yaml', args.weights, args.out)
    coords = torch.from_numpy(seq['coords']).cuda()
    first = first_seen(coords, prefetch(lambda i: (i, *(torch.from_numpy(x).cuda() for x in (read_depth(seq, i), seq['K'][i], seq['poses'][i]))),
                                        list(range(n))))
    frames = view_frames(args.frame, args.stride if args.views == 'qwen3d' else None)
    raw = [read_frame(seq, i) for i in frames]
    views = [to_view(rgb, depth, seq['K'][i]) for (rgb, depth), i in zip(raw, frames)]
    points = np.nonzero(first <= args.frame)[0]
    images = [torch.from_numpy(np.asarray(Image.fromarray(crop).resize((VIEW_W, VIEW_H), Image.Resampling.BILINEAR)).transpose(2, 0, 1).copy())
              for crop, _, _ in views]
    poses = [torch.from_numpy(seq['poses'][i]) for i in frames]
    batch, build_ms = grounder.build(images, [d for _, d, _ in views], poses, [torch.from_numpy(K) for _, _, K in views],
                                     torch.from_numpy(seq['coords'][points]), torch.from_numpy(seq['color'][points]), [args.query])
    prepared, prepare_ms = grounder.prepare(batch)
    masks, scores, query_ms = grounder.query(prepared, 0, k=5)
    full = np.zeros((len(masks), len(first)), bool)
    full[:, points] = masks.numpy()
    np.save(args.out / 'top5_masks.npy', full)
    np.save(args.out / 'top5_scores.npy', scores.numpy())
    (args.out / 'target.txt').write_text(' '.join(args.query[b:e] for b, e in target_spans(args.query)) + '\n')

    # the views for SAM 3 at full resolution: the crop to_view made, its depth, and its K scaled back from 448 x 336
    bundle = {'images': [], 'depths': [], 'intrinsics': [], 'poses': poses, 'scannet_coords': torch.from_numpy(seq['coords'])}
    if 'faces' in seq:  # the mesh triangles, segmented by sam_guided_grounding.py without --segments
        bundle['faces'] = torch.from_numpy(seq['faces'])
    for (crop, _, K), (_, depth) in zip(views, raw):
        x0 = (depth.shape[1] - crop.shape[1]) // 2
        bundle['images'].append(torch.from_numpy(crop.transpose(2, 0, 1).copy()))
        bundle['depths'].append(torch.from_numpy(np.ascontiguousarray(depth[:, x0:x0 + crop.shape[1]])))
        bundle['intrinsics'].append(torch.from_numpy(K * np.array([[crop.shape[1] / VIEW_W], [crop.shape[0] / VIEW_H], [1]], np.float32)))
    torch.save([[bundle]], args.out / 'inputs.pt')
    np.savez(args.out / 'sequence.npz', rgb=seq['rgb'], depth=seq['depth'], scale=seq['scale'], K=seq['K'], poses=seq['poses'],
             coords=seq['coords'], first_seen=first)
    print(json.dumps({'frame': args.frame, 'views': frames.tolist(), 'points': len(points), 'top1_vertices': int(full[0].sum()),
                      'scores': scores.tolist(), 'ms (first call, cold)': [build_ms, prepare_ms, query_ms]}))


if __name__ == '__main__':
    main()
