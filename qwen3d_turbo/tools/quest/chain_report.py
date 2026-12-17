"""Look at method B's answers on the Quest sequences next to Qwen-3D's top 1 (tools/quest/run_chain.py outputs).

    python tools/quest/chain_report.py --seq outputs/quest_cvprw/seq --chain outputs/quest_cvprw/chain \
        --out outputs/quest_cvprw/chain_report [--baseline outputs/quest_cvprw/reference] [--other <a second chain run>]

Qwen-3D env (plyfile, scipy). Per question of each scene:
  Q   Qwen-3D's top 1 on the chain's views (top5_masks.npy row 0), over the mesh vertices seen up to the question;
  B   method B's mask (mask.npy);
  ref the baseline run's top 1 (tools/quest_experiments.py, 32 views over the whole walk, 5 cm fused points) moved to
      the mesh vertices within 6 cm (as tools/quest/mesh.py does), when --baseline is given.
It prints and writes summary.json / summary.md: vertex counts, vertex IoU of B with Q and with ref, Q with ref, B's
branch and the chain's times; and one picture per question (q<k>.jpg): the frame among the chain's views and the
question frame that shows the most of Q and B together, with Q (magenta) and B (cyan) drawn. IoU between two answers is
agreement, not accuracy: there is no ground truth. --other adds the same columns for a second chain run (other views).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

TOOLS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOOLS), str(TOOLS.parent), str(Path(__file__).resolve().parent)]  # tools/quest/ too, also with python -I
from online_display import vertex_map  # noqa: E402
from sequence_io import load_sequence, read_frame, view_frames  # noqa: E402
from report import pixel_mask  # noqa: E402  (tools/quest/report.py: how the vanilla runs are painted)

MAGENTA, CYAN = np.array([255, 0, 255]), np.array([0, 220, 255])  # RGB


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else None


def draw(rgb, mask, colour):
    out = rgb.copy()
    out[mask] = (0.45 * out[mask] + 0.55 * colour).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, tuple(int(c) for c in colour), 3)
    return out


def filled(coords, mask, depth, K, pose):
    """Pixel mask painted the way tools/quest/report.py paints the vanilla runs, so the two compare: each pixel with
    depth is back-projected and takes the label of the nearest mesh vertex within 6 cm, then holes from missing depth
    are closed. The answer itself is per vertex; this only changes how it is painted."""
    if not mask.any():
        return np.zeros(depth.shape, bool)
    m = pixel_mask(coords, mask, np.asarray(pose, np.float64), np.asarray(K, np.float64), depth).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0


def draw_filled(rgb, mask, colour):
    out = rgb.astype(np.float32).copy()
    out[mask] = 0.45 * out[mask] + 0.55 * colour
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, tuple(float(c) for c in colour), 2)
    return np.clip(out, 0, 255).astype(np.uint8)


def label(img, text):
    scale = img.shape[1] / 900
    for colour, thick in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(img, text, (10, int(36 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
    return img


def baseline_on_mesh(path, coords, query):
    from scipy.spatial import cKDTree
    m = np.load(path / "masks.npz")
    queries = list(m["queries"])
    if query not in queries:
        return None
    pts = m["coords"]
    lab = m["probs"][queries.index(query)][0] > 0.5
    d, nn = cKDTree(pts).query(coords, k=1, distance_upper_bound=0.06)
    ok = np.isfinite(d)
    return ok & lab[np.where(ok, nn, 0)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--chain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--other", type=Path, help="a second chain run of the same questions")
    ap.add_argument("--width", type=int, default=640, help="width of each picture panel")
    ap.add_argument("--style", choices=["filled", "vertex"], default="filled",
                    help="filled: painted like the vanilla report (depth back-projected to the nearest vertex, holes "
                         "closed); vertex: each pixel shows the label of the vertex it sees (sawtooth, speckled)")
    ap.add_argument("--panels", action="store_true",
                    help="also write each panel alone, unlabelled (q<k>_Q.jpg, q<k>_B.jpg)")
    args = ap.parse_args()
    rows = []
    for sdir in sorted(p for p in args.chain.iterdir() if (p / "asks.json").exists()):
        scene = sdir.name
        seq = load_sequence(args.seq / scene / scene)
        coords = torch.from_numpy(seq["coords"]).cuda()
        asks = json.loads((sdir / "asks.json").read_text())
        records = {r["question"]: r for r in map(json.loads, (sdir / "chain.jsonl").read_text().splitlines())}
        other = {}
        if args.other and (args.other / scene / "chain.jsonl").exists():
            other = {r["question"]: r for r in map(json.loads, (args.other / scene / "chain.jsonl").read_text().splitlines())}
        out = args.out / scene
        out.mkdir(parents=True, exist_ok=True)
        vmaps = {}
        for k, a in enumerate(asks):
            qdir = sdir / str(k)
            if k not in records or not (qdir / "mask.npy").exists():
                rows.append({"scene": scene, "k": k, **a, "status": "missing"})
                continue
            r = records[k]
            Q = np.load(qdir / "top5_masks.npy")[0]
            B = np.load(qdir / "mask.npy")
            row = {"scene": scene, "k": k, **a, "status": "ok", "target": r["target"], "branch": r["branch"], "start": r["start"],
                   "detections": r["detections"], "q_vertices": int(Q.sum()), "b_vertices": int(B.sum()),
                   "iou_b_q": iou(B, Q), "q_score": float(np.load(qdir / "top5_scores.npy")[0]), "ms": r["ms"]}
            if args.baseline:
                ref = baseline_on_mesh(args.baseline / f"{scene}__ref", seq["coords"], a["query"])
                if ref is not None:
                    row |= {"ref_vertices": int(ref.sum()), "iou_b_ref": iou(B, ref), "iou_q_ref": iou(Q, ref)}
            if k in other and (args.other / scene / str(k) / "mask.npy").exists():
                B2 = np.load(args.other / scene / str(k) / "mask.npy")
                Q2 = np.load(args.other / scene / str(k) / "top5_masks.npy")[0]
                row |= {"other": {"branch": other[k]["branch"], "b_vertices": int(B2.sum()), "iou_b2_b": iou(B2, B),
                                  "iou_q2_q": iou(Q2, Q), "ms": other[k]["ms"]}}
            rows.append(row)
            # the frame that shows the most of Q and B: the chain's views and the question frame
            best, best_px = None, -1
            for f in [*view_frames(a["frame"]).tolist(), a["frame"]]:
                if f not in vmaps:
                    _, depth = read_frame(seq, f)
                    vmaps[f] = vertex_map(coords, *(torch.from_numpy(np.asarray(x)).cuda() for x in (depth, seq["K"][f], seq["poses"][f])))
                vm = vmaps[f]
                px = int(((vm >= 0) & (Q | B)[np.maximum(vm, 0)]).sum())
                if px > best_px:
                    best, best_px = f, px
            rgb, depth = read_frame(seq, best)
            h = int(rgb.shape[0] * args.width / rgb.shape[1])
            if args.style == "filled":
                qm, bm = (filled(seq["coords"], M, depth, seq["K"][best], seq["poses"][best]) for M in (Q, B))
                qimg, bimg = draw_filled(rgb, qm, MAGENTA), draw_filled(rgb, bm, CYAN)
            else:
                vm = vmaps[best]
                qm, bm = (vm >= 0) & Q[np.maximum(vm, 0)], (vm >= 0) & B[np.maximum(vm, 0)]
                qimg, bimg = draw(rgb, qm, MAGENTA), draw(rgb, bm, CYAN)
            qimg, bimg = (cv2.resize(x, (args.width, h), interpolation=cv2.INTER_AREA) for x in (qimg, bimg))
            if args.panels:
                for tag, x in (("Q", qimg), ("B", bimg)):
                    cv2.imwrite(str(out / f"q{k:02d}_{tag}.jpg"), cv2.cvtColor(x, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 90])
            panels = [label(qimg.copy(), f"Qwen-3D top 1 ({row['q_vertices']} v)"),
                      label(bimg.copy(), f"B: {r['branch']} ({row['b_vertices']} v)")]
            sheet = np.concatenate(panels, 1)
            bar = np.full((44, sheet.shape[1], 3), 24, np.uint8)
            cv2.putText(bar, f"{scene}  \"{a['query']}\"  asked on frame {a['frame']} ({a['setting']}), shown: frame {best}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(str(out / f"q{k:02d}.jpg"), cv2.cvtColor(np.concatenate([bar, sheet], 0), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            row["shown_frame"] = best
        print(scene, "done", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2))
    f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    lines = ["| scene | setting | query | target | branch | Q v | B v | IoU(B,Q) | IoU(B,ref) | IoU(Q,ref) | start | top5 ms | B ms | 1st mask ms |"
             + (" other branch | IoU(other,B) | other ms |" if args.other else ""),
             "|---" * (14 + (3 if args.other else 0)) + "|"]
    for r in rows:
        if r["status"] != "ok":
            lines.append(f"| {r['scene']} | {r['setting']} | {r['query']} | missing |" + " |" * 10)
            continue
        line = (f"| {r['scene']} | {r['setting']} | {r['query']} | {r['target']} | {r['branch']} | {r['q_vertices']} | {r['b_vertices']} | "
                f"{f(r['iou_b_q'])} | {f(r.get('iou_b_ref'))} | {f(r.get('iou_q_ref'))} | {r['start']} | {r['ms']['top5']:.0f} | "
                f"{r['ms']['b']:.0f} | {'-' if r['ms']['first_mask'] is None else round(r['ms']['first_mask'])} |")
        if args.other:
            o = r.get("other")
            line += (f" {o['branch']} | {f(o['iou_b2_b'])} | {o['ms']['b']:.0f} |" if o else " - | - | - |")
        lines.append(line)
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
