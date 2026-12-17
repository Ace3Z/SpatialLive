"""Scores the live benchmark (run.py) as a stream: frame k of a question asked on frame q is shown (k - q) / 30 s after the
question and scored against the newest answer ready by then (none before the first: an empty mask). IoU with the target's
ground-truth mask (export_gt.py); a frame where both are empty scores 1.

    python score.py QUESTIONS WALKS RUNS [--stream S] [--iou-at QID@FRAME,...] [--csv FILE]
                                                                          (any env with numpy, OpenCV and pycocotools)

RUNS/<scene>/<qid>.pkl.gz from run.py. Per question: J = mean IoU over its window; J_visible = the same over the frames
whose ground truth shows the target; time to the first non-empty mask; GPU s per minute of video (the grounding plus
the tracker steps). Prints the means over questions (J with a 95% bootstrap interval: 10,000 resamples of questions,
numpy RandomState(0)), the median time to the first mask and the mean GPU s per minute.
--stream: the answers scored (default F, SpatialLive; V: Qwen-3D's projected answer, run.py --qwen-stream; FVMt: EdgeTAM's
default memory, replay_memory.py). --iou-at: also print the IoU of the mask shown on these frames of these questions.
"""
import argparse
import csv
import gzip
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util

sys.path.insert(0, str(Path(__file__).resolve().parent))
from walk import FPS, Walk  # noqa: E402


def score_question(job):
    walks, runs, qu, stream = job
    data = pickle.load(gzip.open(runs / qu['seq'] / f"{qu['qid']}.pkl.gz"))
    st = data['streams'].get(stream)
    if st is None or not len(st['src']):  # no start mask: nothing shown
        st = {'src': np.zeros(0, int), 'ready': np.zeros(0), 'ms': np.zeros(0), 'rle': []}
    walk = Walk(walks / qu['seq'])
    q, end = qu['frame'], qu['end']
    order = np.argsort(st['ready'], kind='stable')
    best, j, ious, visible, first, cache = None, 0, [], [], None, {}
    for k in range(q, end + 1):
        t = walk.t(k, q)
        while j < len(order) and st['ready'][order[j]] <= t + 1e-9:
            i = order[j]
            if best is None or st['src'][i] >= st['src'][best]:
                best = i
            j += 1
        inst = walk.inst(k)
        gt = inst == qu['target']
        if best is None:
            pred = None
        else:
            if best not in cache:
                cache = {best: mask_util.decode({'size': list(gt.shape), 'counts': st['rle'][best].encode()}).astype(bool)}
            pred = cache[best]
        p_any = pred is not None and pred.any()
        if p_any and first is None:
            first = t
        iou = (0.0 if p_any else 1.0) if not gt.any() else (float((pred & gt).sum() / (pred | gt).sum()) if p_any else 0.0)
        ious.append(iou)
        visible.append(gt.any())
    ious, visible = np.array(ious), np.array(visible)
    minutes = (end - q + 1) / FPS / 60
    return {'qid': qu['qid'], 'seq': qu['seq'], 'frame': q, 'J': ious.mean(), 'J_visible': ious[visible].mean() if visible.any() else np.nan,
            'ttfm_s': first if first is not None else np.nan,
            'gpu_s_per_min': (data['extra']['grounding_s'].get(stream, 0.0) + st['ms'].sum() / 1000) / minutes}, ious


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('questions', type=Path)
    ap.add_argument('walks', type=Path)
    ap.add_argument('runs', type=Path)
    ap.add_argument('--stream', default='F', help='the stream scored (default F)')
    ap.add_argument('--iou-at', default='', help='comma list of QID@FRAME')
    ap.add_argument('--csv', type=Path)
    a = ap.parse_args()
    qs = json.loads(a.questions.read_text())
    with ProcessPoolExecutor(min(48, len(qs))) as pool:  # reading the ground truth dominates
        out = list(pool.map(score_question, [(a.walks, a.runs, qu, a.stream) for qu in qs]))
    rows = sorted((r for r, _ in out), key=lambda r: r['qid'])
    J = np.array([r['J'] for r in rows])
    rng = np.random.RandomState(0)
    lo, hi = np.percentile(J[rng.randint(0, len(J), (10000, len(J)))].mean(1), [2.5, 97.5])
    print(f"Live ScanNet++: {len(rows)} questions, {len({(r['seq'], r['frame']) for r in rows})} question frames, "
          f"{len({r['seq'] for r in rows})} scenes")
    print(f"  J {J.mean():.3f} [{lo:.3f}, {hi:.3f}]  J_visible {np.nanmean([r['J_visible'] for r in rows]):.3f}  "
          f"first mask {np.nanmedian([r['ttfm_s'] for r in rows]):.2f} s (median)  GPU s/min {np.mean([r['gpu_s_per_min'] for r in rows]):.1f}")
    ious = {r['qid']: (r['frame'], x) for r, x in out}
    for qid, k in (x.rsplit('@', 1) for x in a.iou_at.split(',') if x):
        q, x = ious[qid]
        print(f'  {qid} frame {k} ({(int(k) - q) / FPS:.1f} s after the question): IoU {x[int(k) - q]:.2f} (stream {a.stream})')
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
