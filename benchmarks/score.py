"""Scores SpatialLive's answers (method_b.py) on a static benchmark, by the rules of Qwen-3D's evaluator: the answer is
restricted to Qwen-3D's KNN subset of the sentence (the points it was scored on); box = axis-aligned box of those points,
hit if IoU > t (qwen3d.utils.bbox_utils, as the evaluator).

    python score.py scannetpp DATA TOP5 B --scannetpp SCANNETPP_DATA [--unique-others] [--csv FILE]
    python score.py arkitscenes DATA TOP5 B [--csv FILE]                                    (qwen3d environment, CPU)

B: the output of method_b.py, or qwen3d for Qwen-3D's own answer (row 0 of its top 5 in TOP5), scored the same way.
scannetpp: Locate 3D val on the main ScanNet++ set (common.main_scenes; SCANNETPP_DATA = the release's data/ folder):
  the target is the annotation's object id; a sentence is scored if its target has a point in the subset (1,913 of 1,931).
  Prints box Acc@0.25 / @0.5, mask Acc@0.25 / @0.5 (mask IoU on the subset > t) and mean mask IoU.
  --unique-others: also the other scenes' sentences whose target label occurs once in the scene's annotation, against
  that object (common.unique_targets; 1,198 more scored, 3,111 in all).
arkitscenes: Locate 3D val on ARKitScenes (all 425 sentences): box Acc@0.25 / @0.5 against the annotation's box of the
  target (gt_boxes), as Locate 3D scores it; ARKitScenes has no mask ground truth.
--csv: one line per sentence with its box IoU (and mask IoU).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from qwen3d.utils.bbox_utils import _get_ious, _set_axis_align_bbox  # noqa: E402


def top1(top5_dir, cap, scene):
    """Qwen-3D's answer per sentence of a scene in method_b.py's format: {'j<json_index>': vertex indices of row 0}."""
    out = {}
    for j, rec in cap.items():
        if rec['scene'] == scene:
            sub = common.subset(top5_dir, scene, rec['idxs_md5'])[0]
            row0 = np.unpackbits(rec['top5_packed'][0], count=rec['n_subset']).astype(bool)
            out[f'j{j}'] = np.flatnonzero(sub)[row0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('benchmark', choices=('scannetpp', 'arkitscenes'))
    ap.add_argument('data', type=Path)
    ap.add_argument('top5', type=Path)
    ap.add_argument('b', help="method_b.py's output, or qwen3d: Qwen-3D's top-1 answer (row 0 of TOP5)")
    ap.add_argument('--scannetpp', type=Path, help="ScanNet++'s data/ folder (scannetpp: the main set)")
    ap.add_argument('--unique-others', action='store_true', help="scannetpp: add the other scenes' unique-label sentences")
    ap.add_argument('--csv', type=Path)
    a = ap.parse_args()
    l3dd = common.annotations(a.data)
    cap = common.top5(a.top5)
    scenes = sorted({r['scene'] for r in cap.values()})
    if a.benchmark == 'scannetpp':
        main_set = set(common.main_scenes(l3dd, a.scannetpp))
        others = common.unique_targets(l3dd, a.scannetpp) if a.unique_others else {}
        others = {j: t for j, t in others.items() if l3dd[j]['scene_id'] not in main_set}
        scenes = [s for s in scenes if s in main_set or any(cap[j]['scene'] == s for j in others if j in cap)]
    rows = []
    for s in scenes:
        coords = common.points(a.data, s)[:, :3]
        b = top1(a.top5, cap, s) if a.b == 'qwen3d' else np.load(Path(a.b) / f'{s}.npz')
        subsets = {}
        for j in sorted(j for j, r in cap.items() if r['scene'] == s):
            if a.benchmark == 'scannetpp' and s not in main_set and j not in others:
                continue
            rec, e = cap[j], l3dd[j]
            if rec['idxs_md5'] not in subsets:
                sub, gt_ids = common.subset(a.top5, s, rec['idxs_md5'])
                subsets[rec['idxs_md5']] = (sub, coords[sub], gt_ids)
            sub, pts, gt_ids = subsets[rec['idxs_md5']]
            full = np.zeros(len(sub), bool)
            full[b[f'j{j}']] = True
            p = full[sub]
            if a.benchmark == 'scannetpp':
                gt = gt_ids == int(others.get(j, e['object_id']))
                if not gt.any():  # the target has no point in the subset: not scored (Qwen-3D's evaluator skips it)
                    continue
                gbox = _set_axis_align_bbox(pts[gt])[None]
                u = (p | gt).sum()
                miou = float((p & gt).sum() / u) if u else 0.0
            else:
                g = e['gt_boxes'][int(e['object_id'])]  # [[xmin, xmax], [ymin, ymax], [zmin, zmax]]
                gbox = np.array([[g[0][0], g[1][0], g[2][0], g[0][1], g[1][1], g[2][1]]])
                miou = None
            box = float(_get_ious(np.array([_set_axis_align_bbox(pts[p])]), gbox)[0, 0]) if p.any() else 0.0
            rows.append({'json_index': j, 'scene': s.split('__')[0], 'box_iou': box, 'mask_iou': miou})
    box = np.array([r['box_iou'] for r in rows])
    vals = [100 * np.mean(box > .25), 100 * np.mean(box > .5)]
    names = ['box@0.25', 'box@0.5']
    if a.benchmark == 'scannetpp':
        miou = np.array([r['mask_iou'] for r in rows])
        vals += [100 * np.mean(miou > .25), 100 * np.mean(miou > .5), 100 * miou.mean()]
        names += ['mask@0.25', 'mask@0.5', 'mIoU']
    title = 'ScanNet++ (Locate 3D val, main set)' if a.benchmark == 'scannetpp' else 'ARKitScenes (Locate 3D val)'
    if a.benchmark == 'scannetpp' and a.unique_others:
        title = "ScanNet++ (Locate 3D val, main set + the other scenes' unique-label sentences)"
    print(f'{title}: {len(rows)} sentences, {len({r["scene"] for r in rows})} scenes')
    print('  ' + ' / '.join(names) + ' (%): ' + ' / '.join(f'{v:.1f}' for v in vals))
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
