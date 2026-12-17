"""Compares two runs of the same benchmark item by item, everything but the times: whether a rerun repeats bit for bit.

    python compare_runs.py static TOP5_A TOP5_B [--b B_A B_B]                     (any env with numpy, CPU)
    python compare_runs.py live RUNS_A RUNS_B [--streams F,V]

static: every sentence of run A (qwen3d_top5.sh's records: sentence, target words, views, top-5 query ids and scores,
  subset; the top-5 masks; Qwen-3D's answer: its query and its mask; the subset and its instance ids) against the same
  sentence of run B; with --b also
  method_b.py's answers (vertex sets) and, where both runs have them, its rows (prompt, views, detections, branch,
  vertices).
live: every question of run A (run.py, replay_memory.py; RUNS/<walk>/<qid>.pkl.gz) against the same question of run B,
  per stream: the answers' source frames, their masks (on the frames both drew: Qwen-3D's projection starts on the frame
  that arrives when it is ready, which moves with its time) and the start (branch, start, start pixels, prompt, views).
  Walk folders and question ids may carry a 'snpp_' prefix on one side (the paper's runs).
Prints the counts of items compared and of items equal.
"""
import argparse
import gzip
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

FIELDS = ('scene', 'text_caption', 'target_words', 'frames', 'top_query', 'top_score', 'n_vertices', 'n_subset', 'idxs_md5')
ROW = ('prompt', 'views', 'detections', 'branch', 'b_vertices')
START = ('branch', 'start', 'start_px', 'prompt', 'views')


def static(a):
    c = Counter()
    A, B = common.top5(a.a), common.top5(a.b_run)
    for s in sorted({r['scene'] for r in A.values()}):
        if a.b:
            za, zb = np.load(a.b[0] / f'{s}.npz'), np.load(a.b[1] / f'{s}.npz')
            rows = [b / f'rows_{s}.jsonl' for b in a.b]
            ra, rb = ({r['json_index']: r for r in map(json.loads, open(f))} if f.exists() else None for f in rows)
        for j in sorted(j for j, r in A.items() if r['scene'] == s):
            x, y = A[j], B[j]
            c['sentences'] += 1
            c['records_equal'] += all(x[f] == y[f] for f in FIELDS)
            c['top5_masks_equal'] += np.array_equal(x['top5_packed'], y['top5_packed'])
            c['top1_query_equal'] += x['top_query'][0] == y['top_query'][0]
            c['top1_masks_equal'] += np.array_equal(x['top5_packed'][0], y['top5_packed'][0])
            sa, sb = common.subset(a.a, s, x['idxs_md5']), common.subset(a.b_run, s, y['idxs_md5'])
            c['subsets_equal'] += np.array_equal(sa[0], sb[0]) and np.array_equal(sa[1], sb[1])
            if a.b:
                c['answers_equal'] += np.array_equal(za[f'j{j}'], zb[f'j{j}'])
                if ra is not None and rb is not None:
                    c['rows_compared'] += 1
                    c['rows_equal'] += all(ra[j][k] == rb[j][k] for k in ROW)
    return c


def live(a):
    c = Counter()
    strip = lambda n: n.removeprefix('snpp_')  # noqa: E731
    other = {(strip(p.parent.name), strip(p.name)): p for p in a.b_run.glob('*/*.pkl.gz')}
    for p in sorted(a.a.glob('*/*.pkl.gz')):
        q = other.get((strip(p.parent.name), strip(p.name)))
        if q is None:
            c['questions_missing_in_B'] += 1
            continue
        x, y = pickle.load(gzip.open(p)), pickle.load(gzip.open(q))
        c['questions'] += 1
        for s in a.streams.split(','):
            u, v = x['streams'][s], y['streams'][s]
            c[f'{s}_frames_equal'] += np.array_equal(u['src'], v['src'])
            shared = sorted(set(u['src'].tolist()) & set(v['src'].tolist()))
            iu, iv = {k: i for i, k in enumerate(u['src'].tolist())}, {k: i for i, k in enumerate(v['src'].tolist())}
            c[f'{s}_masks_equal'] += (len(u['src']) == 0) == (len(v['src']) == 0) and (
                len(u['src']) == 0 or bool(shared) and all(u['rle'][iu[k]] == v['rle'][iv[k]] for k in shared))
            iu, iv = x['extra']['info'].get(s) or {}, y['extra']['info'].get(s) or {}
            c[f'{s}_start_equal'] += all(iu.get(k) == iv.get(k) for k in START)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=('static', 'live'))
    ap.add_argument('a', type=Path)
    ap.add_argument('b_run', type=Path)
    ap.add_argument('--b', nargs=2, type=Path, help="static: method_b.py's outputs of the two runs")
    ap.add_argument('--streams', default='F', help='live: comma list (default F)')
    a = ap.parse_args()
    print(json.dumps(static(a) if a.kind == 'static' else live(a)))


if __name__ == '__main__':
    main()
