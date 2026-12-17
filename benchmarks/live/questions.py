"""The live questions: every Locate 3D sentence of the main ScanNet++ set (common.main_scenes), asked on the walk of its
scene (export_gt.py) on the first frame whose ground truth shows >= 2% of the image as the target, else on the first frame
at half its largest coverage; the question's window is 30 s, or to the last frame. Text = the annotation's tokens joined,
lower case (as Qwen-3D's loader builds the sentence). Targets the walk never shows are left out (counted).

    python questions.py DATA SCANNETPP_DATA WALKS OUT_JSON [--scenes a,b] [--unique-others]
                                                                                 (any env with numpy and OpenCV)

DATA: the ScanNet++ data root (common.py); SCANNETPP_DATA: the release's data/ folder. Main set: 1,923 questions on 372
frames of 21 walks. --unique-others: also the other scenes' sentences whose target label occurs once in the scene's
annotation, about that object (common.unique_targets, as score.py --unique-others; 1,199 questions on 29 more walks).
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

FPS, WINDOW_S, CLEAR = 30, 30.0, 0.02


def coverage(path, top):
    inst = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return np.bincount(inst.ravel(), minlength=top)[:top] / inst.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data', type=Path)
    ap.add_argument('scannetpp', type=Path, help="ScanNet++'s data/ folder")
    ap.add_argument('walks', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--scenes', default='', help='comma list (default: the whole main set)')
    ap.add_argument('--unique-others', action='store_true', help="add the other scenes' unique-label sentences")
    a = ap.parse_args()
    l3dd = common.annotations(a.data)
    scenes = common.main_scenes(l3dd, a.scannetpp)
    target = {j: int(e['object_id']) for j, e in enumerate(l3dd) if e['scene_id'] in scenes}
    if a.unique_others:
        target = {j: int(t) for j, t in common.unique_targets(l3dd, a.scannetpp).items()} | target
        scenes = sorted({l3dd[j]['scene_id'] for j in target})
    if a.scenes:
        scenes = [s for s in scenes if s in a.scenes.split(',')]
    questions, skipped = [], []
    for scene in scenes:
        js = [j for j, e in enumerate(l3dd) if e['scene_id'] == scene and j in target]
        n = len(np.load(a.walks / scene / 'poses.npy'))
        top = max(target[j] for j in js) + 2
        with ThreadPoolExecutor(32) as pool:  # the ground truth of every frame, read in parallel
            cover = np.stack(list(pool.map(lambda i: coverage(a.walks / scene / 'inst' / f'{i:06d}.png', top), range(n))))
        for j in js:
            t = target[j] + 1
            v = cover[:, t]
            if v.max() == 0:
                skipped.append(j)
                continue
            hit = np.nonzero(v >= CLEAR)[0]
            ask = int(hit[0]) if len(hit) else int(np.nonzero(v >= 0.5 * v.max())[0][0])
            questions.append({'qid': f'{scene}_{j}', 'seq': scene, 'json_index': j, 'text': ' '.join(l3dd[j]['token']).lower(),
                              'frame': ask, 'end': min(n - 1, ask + int(WINDOW_S * FPS)), 'target': t})
    a.out.write_text(json.dumps(questions, indent=1))
    print(json.dumps({'questions': len(questions), 'question_frames': len({(q['seq'], q['frame']) for q in questions}),
                      'scenes': len(scenes), 'never_shown': len(skipped)}))


if __name__ == '__main__':
    main()
