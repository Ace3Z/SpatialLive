"""Compare two runs of tools/quest_experiments.py variant by variant: top-1 masks, scores and timings.

    python tools/quest/compare.py RUN_A RUN_B [--only office_desk_01__ref,office_desk_01__n8] [--json out.json]

RUN_A and RUN_B are <out>/<tag> folders (one sub-folder per variant with result.json and masks.npz). Per query it
prints the top-1 score in both runs, the IoU of the two top-1 masks (probability > 0.5, on the scene points; only
meaningful when both runs built the same points, which is checked; '-' when both masks are empty), the point counts and the query time. Agreement
between runs is not accuracy: there is no ground truth for these recordings.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(vdir):
    result = json.loads((vdir / "result.json").read_text())
    data = np.load(vdir / "masks.npz")
    return result, data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--only", default="")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    names = sorted(p.name for p in args.b.iterdir() if (p / "result.json").exists() and (args.a / p.name / "result.json").exists())
    rows = []
    for name in names:
        if only and name not in only:
            continue
        (ra, da), (rb, db) = load(args.a / name), load(args.b / name)
        same_points = da["coords"].shape == db["coords"].shape and np.array_equal(da["coords"], db["coords"])
        qa = {q["query"]: q for q in ra["queries"]}
        print(f"\n{name}: points {len(da['coords'])} vs {len(db['coords'])}, identical points: {same_points}, "
              f"prepare {ra.get('prepare_s', 0):.2f} s vs {rb.get('prepare_s', 0):.2f} s")
        print(f"  {'query':22s} {'score A':>8s} {'score B':>8s} {'IoU':>6s} {'pts A':>6s} {'pts B':>6s} {'ms A':>6s} {'ms B':>6s}")
        qnames_a = list(da["queries"])
        for qi, q in enumerate(rb["queries"]):
            a = qa.get(q["query"])
            if a is None:
                continue
            ma = da["probs"][qnames_a.index(q["query"])][0] > 0.5
            mb = db["probs"][qi][0] > 0.5
            union = (ma | mb).sum()
            iou = float((ma & mb).sum() / union) if same_points and union else None  # None: both empty, or other points
            row = {"variant": name, "query": q["query"], "score_a": a["top_scores"][0], "score_b": q["top_scores"][0],
                   "iou": iou, "points_a": int(ma.sum()), "points_b": int(mb.sum()), "ms_a": a["wall_ms"], "ms_b": q["wall_ms"]}
            rows.append(row)
            print(f"  {q['query']:22s} {row['score_a']:8.4f} {row['score_b']:8.4f} "
                  f"{'-' if iou is None else f'{iou:.3f}':>6s} {row['points_a']:6d} {row['points_b']:6d} {row['ms_a']:6.0f} {row['ms_b']:6.0f}")
        for x, y in zip(ra.get("qa", []), rb.get("qa", [])):
            if x["answer"] != y["answer"]:
                print(f"  QA differs: {x['question']!r}: {x['answer']!r} vs {y['answer']!r}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
