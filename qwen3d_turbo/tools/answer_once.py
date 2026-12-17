"""Answer questions about the room once with Qwen-3D on the frames seen up to the question: its text generation, as for
ScanQA and SQA3D, on the same input as tools/ground_once.py.

    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_HOME=<Qwen-3D HF home> <Qwen-3D env>/bin/python -I tools/answer_once.py \
        SEQUENCE "What colour is the sofa?" ["Is there an oven?" ...] --frame N --weights qwen3d_3b.pth

SEQUENCE as tools/sequence_io.py reads it (Replica rendered by NICE-SLAM, or a raw ARKitScenes scene); N is the frame the
questions are asked on. The input is the one tools/ground_once.py builds (--views, --stride as there): the scene is
prepared once and each question is answered on it. Prints one JSON line per question: the question, Qwen-3D's answer
and the time of the answer. Answers are short ("green", "yes", "under kitchen counter"). On our headset recordings colour
and presence answers were mostly right; counting and "will it fit" answers were not reliable.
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
    parser.add_argument('questions', nargs='+', help='questions about the room')
    parser.add_argument('--frame', type=int, required=True, help='index of the frame the questions are asked on')
    parser.add_argument('--weights', required=True, type=Path, help='Qwen-3D checkpoint')
    parser.add_argument('--views', choices=('qwen3d', 'all'), default='qwen3d',
                        help="qwen3d: Qwen-3D's rule, every --stride-th frame up to --frame, at most 450 (default); "
                             'all: 24 over frames 0..--frame')
    parser.add_argument('--stride', type=int, default=STRIDE,
                        help="Qwen-3D's preparation stride in frames of the sequence (default 20: ScanNet, Replica; ScanNet++ iPhone: 30)")
    args = parser.parse_args(argv)
    from online_grounding import OnlineGrounder

    seq = load_sequence(args.sequence)
    n = len(seq['poses'])
    assert 0 <= args.frame < n, f'--frame {args.frame}: the sequence has {n} frames'
    # the model first: its deterministic switch (on by default) must come before the first matmul (first_seen)
    grounder = OnlineGrounder(TOOLS.parent / 'qwen3d/configs/qwen_3d.yaml', args.weights)
    coords = torch.from_numpy(seq['coords']).cuda()
    first = first_seen(coords, prefetch(lambda i: (i, *(torch.from_numpy(x).cuda() for x in (read_depth(seq, i), seq['K'][i], seq['poses'][i]))),
                                        list(range(n))))
    frames = view_frames(args.frame, args.stride if args.views == 'qwen3d' else None)
    views = [to_view(*read_frame(seq, i), seq['K'][i]) for i in frames]
    points = np.nonzero(first <= args.frame)[0]
    images = [torch.from_numpy(np.asarray(Image.fromarray(crop).resize((VIEW_W, VIEW_H), Image.Resampling.BILINEAR)).transpose(2, 0, 1).copy())
              for crop, _, _ in views]
    poses = [torch.from_numpy(seq['poses'][i]) for i in frames]
    batch, build_ms = grounder.build(images, [d for _, d, _ in views], poses, [torch.from_numpy(K) for _, _, K in views],
                                     torch.from_numpy(seq['coords'][points]), torch.from_numpy(seq['color'][points]), args.questions[:1])
    prepared, prepare_ms = grounder.prepare(batch)
    for question in args.questions:
        answer, answer_ms = grounder.answer(prepared, question)
        print(json.dumps({'frame': args.frame, 'views': len(frames), 'question': question, 'answer': answer,
                          'ms': round(answer_ms), 'scene ms (once)': [round(build_ms), round(prepare_ms)]}), flush=True)


if __name__ == '__main__':
    main()
