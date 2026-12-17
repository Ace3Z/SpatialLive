"""Compares SpatialLive with Qwen-3D on the live benchmark from score.py's per-question CSVs (--csv): OURS (score.py
--stream F) and QWEN (score.py --stream V, Qwen-3D's projected answer).

    python analyze.py QUESTIONS OURS QWEN [--runs RUNS] [--data DATA --scannetpp SCANNETPP_DATA [--static CSV]]
                                                                                     (any env with numpy, CPU)

Prints J_visible of both (the mean over questions, as score.py) and the questions on which each never shows a mask.
--runs: SpatialLive's runs (run.py): J_visible of both where SAM 3 finds nothing, in 3D (branch no_sam3_candidate: the
  3D answer is Qwen-3D's) and on the question frame (start no_detection: EdgeTAM starts from that answer's projection).
--data, --scannetpp: the ScanNet++ data root (common.py) and the release's data/ folder: J_visible on unique and on
  look-alike targets (as ../analyze.py), and the questions against the main set's sentences: those never shown, and with
  --static (score.py's CSV of the main set) the questions whose sentence Qwen-3D's scorer drops.
"""
import argparse
import csv
import gzip
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def load(path):
    return {r['qid']: (float(r['J_visible']), float(r['ttfm_s'])) for r in csv.DictReader(open(path))}


def line(name, ours, qwen, qids):
    a, b = np.nanmean([ours[q][0] for q in qids]), np.nanmean([qwen[q][0] for q in qids])
    print(f'{name}: {len(qids)} questions; J_visible SpatialLive {a:.3f}, Qwen-3D {b:.3f} ({a / b:.2f}x)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('questions', type=Path)
    ap.add_argument('ours', type=Path)
    ap.add_argument('qwen', type=Path)
    ap.add_argument('--runs', type=Path, help="SpatialLive's runs (run.py)")
    ap.add_argument('--data', type=Path, help='ScanNet++ data root (with --scannetpp)')
    ap.add_argument('--scannetpp', type=Path, help="ScanNet++'s data/ folder (with --data)")
    ap.add_argument('--static', type=Path, help="score.py's CSV of the main set")
    a = ap.parse_args()
    qs = {q['qid']: q for q in json.loads(a.questions.read_text())}
    ours, qwen = load(a.ours), load(a.qwen)
    qids = sorted(set(qs) & set(ours) & set(qwen))
    line('All', ours, qwen, qids)
    for name, r in (('SpatialLive', ours), ('Qwen-3D', qwen)):
        n = sum(np.isnan(r[q][1]) for q in qids)
        print(f'  {name} never shows a mask on {n} questions ({100 * n / len(qids):.1f}%)')
    if a.runs:
        def how(q):
            info = pickle.load(gzip.open(a.runs / qs[q]['seq'] / f'{q}.pkl.gz'))['extra']['info']['F']
            return info['branch'], info['start']
        with ThreadPoolExecutor(16) as pool:
            start = dict(zip(qids, pool.map(how, qids)))
        line('SAM 3 finds nothing (branch no_sam3_candidate, start no_detection)', ours, qwen,
             [q for q in qids if start[q] == ('no_sam3_candidate', 'no_detection')])
    if a.data:
        l3dd = common.annotations(a.data)
        main_set = set(common.main_scenes(l3dd, a.scannetpp))
        unique = common.unique_targets(l3dd, a.scannetpp)
        line('Unique targets', ours, qwen, [q for q in qids if qs[q]['json_index'] in unique])
        line('Look-alike targets', ours, qwen, [q for q in qids if qs[q]['json_index'] not in unique])
        main = {j for j, e in enumerate(l3dd) if e['scene_id'] in main_set}
        asked = {qs[q]['json_index'] for q in qids}
        print(f'Main set: {len(main)} sentences, {len(main & asked)} asked on {len({(qs[q]["seq"], qs[q]["frame"]) for q in qids})} '
              f'frames, {len(main - asked)} never shown')
        if a.static:
            scored = {int(r['json_index']) for r in csv.DictReader(open(a.static))}
            print(f"  Qwen-3D's scorer drops {len(main - scored)} of the sentences: {len(main - scored - asked)} never shown, "
                  f'{len((main - scored) & asked)} asked')


if __name__ == '__main__':
    main()
