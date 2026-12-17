"""Compares SpatialLive with Qwen-3D on a static benchmark from score.py's per-sentence CSVs (--csv): OURS (score.py on
method_b.py's output) and QWEN (score.py ... qwen3d), on the sentences both scored.

    python analyze.py OURS QWEN [OURS2 QWEN2] [--branches B] [--data DATA --scannetpp SCANNETPP_DATA] [--sentences J,J]
                                                                                     (any env with numpy, CPU)

Prints both methods' scores and the gain (OURS - QWEN, in points) per metric: box Acc@0.25 / @0.5 and, on ScanNet++,
mask Acc@0.25 / @0.5 and mIoU.
OURS2 QWEN2: a second pair (e.g. score.py --unique-others): its gains too, and the change from the first pair's.
--branches B: method_b.py's output (rows_<scene>.jsonl): per branch of the combination (sam_guided_grounding.ground) its
  sentences, its part of the mIoU gain (points over all sentences) and its share of our misses at 0.25 (box, mask).
--data, --scannetpp: the ScanNet++ data root (common.py) and the release's data/ folder: the size of the main set
  (common.main_scenes) and the scores on unique targets (the target's label occurs once in the scene's annotation,
  common.unique_targets) and on look-alike ones (another object has the same label).
--sentences: the box and mask IoU of these sentences (json index) for both methods.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

NAMES = ['box@0.25', 'box@0.5', 'mask@0.25', 'mask@0.5', 'mIoU']


def load(path):
    """{json_index: (scene, box IoU, mask IoU or None)}"""
    return {int(r['json_index']): (r['scene'], float(r['box_iou']), float(r['mask_iou']) if r['mask_iou'] else None)
            for r in csv.DictReader(open(path))}


def scores(rows):
    box = np.array([r[1] for r in rows])
    out = [100 * np.mean(box > .25), 100 * np.mean(box > .5)]
    if rows[0][2] is not None:
        m = np.array([r[2] for r in rows])
        out += [100 * np.mean(m > .25), 100 * np.mean(m > .5), 100 * m.mean()]
    return np.array(out)


def table(name, ours, qwen, keys):
    a, b = scores([ours[j] for j in keys]), scores([qwen[j] for j in keys])
    print(f'{name}: {len(keys)} sentences; ' + ' / '.join(NAMES[:len(a)]) + ' (%)')
    print('  SpatialLive ' + ' / '.join(f'{v:.1f}' for v in a))
    print('  Qwen-3D     ' + ' / '.join(f'{v:.1f}' for v in b))
    print('  gain        ' + ' / '.join(f'{v:+.1f}' for v in a - b) + f'   (higher on every metric: {"yes" if (a > b).all() else "no"})')
    return a - b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csvs', nargs='+', type=Path, help='OURS QWEN [OURS2 QWEN2]')
    ap.add_argument('--branches', type=Path, help="method_b.py's output folder")
    ap.add_argument('--data', type=Path, help='ScanNet++ data root (with --scannetpp)')
    ap.add_argument('--scannetpp', type=Path, help="ScanNet++'s data/ folder (with --data)")
    ap.add_argument('--sentences', default='', help='comma list of json indices')
    a = ap.parse_args()
    assert len(a.csvs) in (2, 4), 'OURS QWEN [OURS2 QWEN2]'
    ours, qwen = load(a.csvs[0]), load(a.csvs[1])
    keys = sorted(set(ours) & set(qwen))
    gain = table('All', ours, qwen, keys)
    if len(a.csvs) == 4:
        o2, q2 = load(a.csvs[2]), load(a.csvs[3])
        keys2 = sorted(set(o2) & set(q2))
        gain2 = table(f'Second pair ({len(set(keys2) - set(keys))} sentences not in the first)', o2, q2, keys2)
        print('  gain change ' + ' / '.join(f'{v:+.1f}' for v in gain2 - gain) +
              f'   (largest change {np.abs(gain2 - gain).max():.2f} points)')
    if a.branches:
        branch = {}
        for f in sorted(a.branches.glob('rows_*.jsonl')):
            branch.update({x['json_index']: x['branch'] for x in map(json.loads, open(f))})
        by = defaultdict(list)
        for j in keys:
            by[branch[j]].append(j)
        miss_box = sum(ours[j][1] <= .25 for j in keys)
        miss_mask = sum(ours[j][2] <= .25 for j in keys)
        print(f'By branch: sentences (share), part of the mIoU gain (points), share of our misses at 0.25 '
              f'(box: {miss_box}, mask: {miss_mask})')
        for b in sorted(by, key=lambda b: -len(by[b])):
            js = by[b]
            part = 100 * sum(ours[j][2] - qwen[j][2] for j in js) / len(keys)
            mb, mm = sum(ours[j][1] <= .25 for j in js), sum(ours[j][2] <= .25 for j in js)
            print(f'  {b:18s} {len(js):5d} ({100 * len(js) / len(keys):4.1f}%)  {part:+.2f}  '
                  f'box {100 * mb / miss_box:.1f}%, mask {100 * mm / miss_mask:.1f}%')
    if a.data:
        l3dd = common.annotations(a.data)
        main_set = set(common.main_scenes(l3dd, a.scannetpp))
        unique = common.unique_targets(l3dd, a.scannetpp)
        in_main = [j for j, e in enumerate(l3dd) if e['scene_id'] in main_set]
        print(f'Annotation: {len({e["scene_id"] for e in l3dd})} scenes, {len(l3dd)} sentences; main set: {len(main_set)} scenes, '
              f'{len(in_main)} sentences, {len(set(in_main) & set(keys))} of them scored here; other scenes: '
              f'{sum(1 for j in unique if l3dd[j]["scene_id"] not in main_set)} sentences with a unique target label')
        table('Unique targets', ours, qwen, [j for j in keys if j in unique])
        table('Look-alike targets', ours, qwen, [j for j in keys if j not in unique])
    for j in (int(x) for x in a.sentences.split(',') if x):
        iou = lambda r: f'box IoU {r[1]:.2f}' + (f', mask IoU {r[2]:.2f}' if r[2] is not None else '')  # noqa: E731
        print(f'Sentence {j} ({ours[j][0]}): SpatialLive {iou(ours[j])}; Qwen-3D {iou(qwen[j])}')


if __name__ == '__main__':
    main()
