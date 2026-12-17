"""Follow one object with EdgeTAM from a start mask: the step after a single grounding.

    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -I tools/track_mask.py FRAMES --start N \
        (--mask start.png | --vertex-mask mask.npy --text WORDS [--start-from sam3|projection]) --out OUT [--end M] \
        [--pattern 'frame*.jpg'] [--fps 30]

A person asks for an object; the grounding runs once, elsewhere, and leaves the object's mask for frame N. This tool
runs no grounding: it starts the Tracker of tools/track_edgetam.py on frame N with a start mask from it and steps it on
every following frame, to the last one (or --end, exclusive). Env with transformers >= 5 (EdgeTAM) and, for --start-from sam3,
the sam3 package; one GPU.

FRAMES: a folder of RGB frames (sorted by name; --pattern), or OUT/sequence.npz of tools/ground_once.py (the frames,
depth, K, poses and mesh vertices of a Replica or ARKitScenes sequence as tools/sequence_io.py loads them).
--mask: PNG at the frame size, non-zero = object. --vertex-mask: .npy, bool over the mesh vertices of sequence.npz (the 3D
answer of tools/sam_guided_grounding.py). With it the start mask is, by default (--start-from sam3),
SAM 3's detection of --text (the target words, target.txt) on the full frame N, the 3D
answer only picking which: the detection whose lifted vertices have the largest vertex IoU with it; if none overlaps it,
the one with the best SAM 3 score; if SAM 3 finds nothing, the 3D answer drawn on frame N. --start-from projection: always
that drawing (frame N's pose and depth, tools/online_display.py).
Writes OUT/masks.jsonl (per frame: frame, COCO RLE, score, present, ms; the start frame has the start mask, no score) and
OUT/overlay.mp4 (mp4v), and prints the time per frame (the tracker step alone, frames already read) and where the start
mask came from (png, projection, or the sam3 start's overlap / best_score / no_detection).
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util

TOOLS = Path(__file__).resolve().parent
sys.path[:0] = [str(TOOLS), str(TOOLS.parent)]  # tools/ first: a site-packages "tools" would shadow it
from sam_guided_grounding import Sam3Text, geometries, lift  # noqa: E402
from sequence_io import FPS, overlay, prefetch, read_depth  # noqa: E402
from track_edgetam import Track, Tracker  # noqa: E402


def track(frames, mask, tracker):
    """(frame, Track, ms) per frame of `frames` (RGB uint8 arrays, the first being the start frame): the start mask, then
    the tracker's answer, with the time of tracker.step."""
    frames = iter(frames)
    first = next(frames)
    tracker.start(first, {1: mask})
    yield first, Track(mask, float('nan'), True), 0.0
    for frame in frames:
        tick = time.perf_counter()
        answer = tracker.step(frame)[1]
        yield frame, answer, (time.perf_counter() - tick) * 1000


def sam3_start(sam, rgb, depth, K, pose, coords, answer, noun):
    """SAM 3's detection of the noun on the full frame that best matches the 3D answer (bool over coords, GPU): the
    largest vertex IoU of its lifted vertices with it; if none overlaps it, the best SAM 3 score. (bool H x W mask, 'overlap'
    or 'best_score'), or (None, 'no_detection'). depth, K (at the depth's size), pose: the frame's, torch on the GPU."""
    masks, scores = sam.detect(sam.embed(rgb), noun)
    if not len(masks):
        return None, 'no_detection'
    lifted = lift(masks, geometries(coords, [{'depth': depth, 'intrinsic': K, 'pose': pose}])[0])
    iou = (lifted & answer).sum(1).float() / (lifted | answer).sum(1).float().clamp(min=1)
    j, how = (int(iou.argmax()), 'overlap') if float(iou.max()) > 0 else (int(scores.argmax()), 'best_score')
    return masks[j].cpu().numpy().astype(bool), how


def start_mask(args, seq):
    """The start mask and where it came from: 'png', 'projection', or sam3_start's answer ('no_detection': projection)."""
    if args.mask:
        return cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE) > 0, 'png'
    import torch
    from online_display import show, vertex_map
    assert seq is not None, '--vertex-mask needs FRAMES = sequence.npz of tools/ground_once.py'
    vertices = np.load(args.vertex_mask).astype(bool)
    assert len(vertices) == len(seq['coords']), 'the vertex mask is not over the mesh of this sequence'
    coords, depth, K, pose = (torch.from_numpy(np.asarray(x)).cuda() for x in (seq['coords'], read_depth(seq, args.start), seq['K'][args.start], seq['poses'][args.start]))
    how = 'projection'
    if args.start_from == 'sam3':
        rgb = cv2.cvtColor(cv2.imread(str(seq['rgb'][args.start])), cv2.COLOR_BGR2RGB)
        mask, how = sam3_start(Sam3Text(), rgb, depth, K, pose, coords, torch.from_numpy(vertices).cuda(), args.text.removeprefix('the '))
        if mask is not None:
            return mask, how
    return show(vertices, vertex_map(coords, depth, K, pose)), how


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('frames', type=Path, help='folder of RGB frames, or sequence.npz of tools/ground_once.py')
    parser.add_argument('--start', type=int, required=True, help='index of the frame the start mask belongs to')
    given = parser.add_mutually_exclusive_group(required=True)
    given.add_argument('--mask', type=Path, help='start mask, PNG at the frame size')
    given.add_argument('--vertex-mask', type=Path, help='start mask over the mesh vertices of sequence.npz (.npy, bool)')
    parser.add_argument('--start-from', choices=('sam3', 'projection'), default='sam3',
                        help="with --vertex-mask: SAM 3's detection on frame --start that the 3D answer picks (default), or the 3D answer drawn there")
    parser.add_argument('--text', help="SAM 3's prompt for --start-from sam3: the target words (ground_once.py's target.txt)")
    parser.add_argument('--end', type=int, help='frame index to stop before (default: all)')
    parser.add_argument('--pattern', default='*.jpg', help='frame file pattern in a folder')
    parser.add_argument('--fps', type=float, default=FPS, help='frame rate of the overlay video')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.vertex_mask and args.start_from == 'sam3' and not args.text:
        parser.error('--start-from sam3 (the default) needs --text, the target words; or pass --start-from projection')
    seq = dict(np.load(args.frames)) if args.frames.suffix == '.npz' else None
    paths = [str(p) for p in seq['rgb']] if seq is not None else sorted(map(str, args.frames.glob(args.pattern)))
    paths = paths[args.start:args.end]
    assert paths, f'no frame {args.start} in {args.frames}'
    mask, how = start_mask(args, seq)
    frames = prefetch(lambda p: cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), paths)
    first = next(frames)
    assert mask.shape == first.shape[:2], f'start mask {mask.shape} is not the frame size {first.shape[:2]}'
    assert mask.any(), 'the start mask is empty'

    args.out.mkdir(parents=True, exist_ok=True)
    h, w = mask.shape
    writer = cv2.VideoWriter(str(args.out / 'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (w, h))
    times = []
    with open(args.out / 'masks.jsonl', 'w') as log:
        for k, (frame, answer, ms) in enumerate(track(itertools.chain([first], frames), mask, Tracker())):
            rle = mask_util.encode(np.asfortranarray(answer.mask.astype(np.uint8)))
            rle['counts'] = rle['counts'].decode()
            log.write(json.dumps({'frame': args.start + k, 'rle': rle, 'score': None if k == 0 else answer.score,
                                  'present': bool(answer.present), 'ms': round(ms, 3)}) + '\n')
            times += [ms] if k else []
            writer.write(overlay(frame, answer.mask, 'start mask' if k == 0 else f'tracked, {k / args.fps:.1f} s'))
    writer.release()
    if times:
        print(json.dumps({'start': how, 'frames': len(paths), 'step_ms_median': float(np.median(times)), 'step_ms_p95': float(np.percentile(times, 95)),
                          'step_ms_max': float(np.max(times)), 'fps_at_median': 1000 / float(np.median(times))}))


if __name__ == '__main__':
    main()
