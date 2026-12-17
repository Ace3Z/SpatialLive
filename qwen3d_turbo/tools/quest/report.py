"""Qualitative report for the Quest experiments (tools/quest_experiments.py): static HTML with images.

    python tools/quest/report.py --data <dataset root> --exp outputs/quest_exp --out outputs/quest_exp/report

For each scene and grounding query, every variant's top mask is drawn on the same frame (chosen as the reference
mask's best view, with a depth test so hidden mask points are not drawn), next to the reference top-down view.
Consistency = IoU of a variant's mask with the reference mask, both transferred to the reference point cloud
(nearest neighbour within 6 cm). There is no ground truth: consistency is agreement, not accuracy.
"""

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quest_experiments import Sequence, render_depth  # noqa: E402

TILE = 256
MASK_RGB = np.array([255, 0, 255], np.float32)
GROUPS = [
    ("Number of views", ["n8", "n16", "ref", "n64", "n96"]),
    ("Coverage of the walk", ["win25", "win50", "ref"]),
    ("Pose error (per view, Gaussian)", ["ref", "rot1", "rot3", "trans2", "trans5"]),
    ("Pose timing offset", ["dt-33", "ref", "dt+33", "dt+100"]),
    ("Image size", ["le336", "ref", "le640"]),
]
LABEL = {"ref": "reference (32 views)", "n8": "8 views", "n16": "16 views", "n64": "64 views", "n96": "96 views",
         "win25": "first 25 % of walk", "win50": "first 50 % of walk", "rot1": "rot 1°", "rot3": "rot 3°",
         "trans2": "trans 2 cm", "trans5": "trans 5 cm", "dt-33": "pose -33 ms", "dt+33": "pose +33 ms",
         "dt+100": "pose +100 ms", "le336": "336 px", "le640": "640 px"}


def load(vdir):
    r = json.loads((vdir / "result.json").read_text())
    m = np.load(vdir / "masks.npz") if (vdir / "masks.npz").exists() else None
    return r, m


def transfer(src_pts, src_mask, dst_pts, radius=0.06):
    """Mask on dst points: the mask value of the nearest src point within radius."""
    if src_mask.sum() == 0:
        return np.zeros(len(dst_pts), bool)
    try:
        from scipy.spatial import cKDTree
        d, i = cKDTree(src_pts).query(dst_pts, k=1, distance_upper_bound=radius)
        ok = np.isfinite(d)
        out = np.zeros(len(dst_pts), bool)
        out[ok] = src_mask[i[ok]]
        return out
    except ImportError:
        import torch
        a, b = torch.from_numpy(dst_pts).cuda(), torch.from_numpy(src_pts).cuda()
        best_d, best_i = [], []
        for c in torch.split(a, 20000):
            dd = torch.cdist(c, b)
            v, i = dd.min(1)
            best_d.append(v); best_i.append(i)
        d, i = torch.cat(best_d).cpu().numpy(), torch.cat(best_i).cpu().numpy()
        return (d <= radius) & src_mask[i]


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def project_visible(points, T, K, depth, size, tol=0.06):
    cam = (points - T[:3, 3]) @ T[:3, :3]
    ok = cam[:, 2] > 0.1
    u = np.full(len(points), -1)
    v = np.full(len(points), -1)
    u[ok] = np.round(K[0, 0] * cam[ok, 0] / cam[ok, 2] + K[0, 2]).astype(int)
    v[ok] = np.round(K[1, 1] * cam[ok, 1] / cam[ok, 2] + K[1, 2]).astype(int)
    inside = ok & (u >= 0) & (u < size) & (v >= 0) & (v < size)
    vis = np.zeros(len(points), bool)
    d = depth[v[inside], u[inside]]
    vis[np.flatnonzero(inside)] = (d == 0) | (cam[inside, 2] < d + tol)
    return u, v, vis


_TREES = {}


def pixel_mask(points, mask, T, K, depth, radius=0.06):
    """Mask per pixel: each pixel with depth is back-projected and takes the label of the nearest scene point within
    radius. The model labels 5 cm scene points; this only fills the image between them along the observed surface."""
    from scipy.spatial import cKDTree
    key = id(points)
    if key not in _TREES or _TREES[key][0] is not points:
        _TREES[key] = (points, cKDTree(points))
    tree = _TREES[key][1]
    v, u = np.nonzero(depth)
    z = depth[v, u]
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    world = cam @ T[:3, :3].T + T[:3, 3]
    d, i = tree.query(world, k=1, distance_upper_bound=radius)
    ok = np.isfinite(d)
    out = np.zeros(depth.shape, bool)
    out[v[ok], u[ok]] = mask[i[ok]]
    return out


def draw_mask(img, points, mask, T, K, depth):
    import cv2
    out = img.astype(np.float32).copy()
    if mask.any():
        m = pixel_mask(points, mask, T, K, depth).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # holes from missing depth
        sel = m > 0
        out[sel] = 0.45 * out[sel] + 0.55 * MASK_RGB
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, tuple(float(c) for c in MASK_RGB), 2)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((TILE, TILE), Image.BILINEAR)


def top_down(points, colours, mask):
    xy = points[:, :2]
    lo, hi = xy.min(0), xy.max(0)
    scale = (TILE - 12) / max(hi - lo)
    px = ((xy - lo) * scale + 6).astype(int)
    img = np.full((TILE, TILE, 3), 245, np.uint8)
    order = np.argsort(points[:, 2])  # higher points drawn last
    img[TILE - 1 - px[order, 1], px[order, 0]] = colours[order]
    m = mask
    img[TILE - 1 - px[m, 1], px[m, 0]] = MASK_RGB.astype(np.uint8)
    for dx in (-1, 1):
        img[np.clip(TILE - 1 - px[m, 1], 0, TILE - 1), np.clip(px[m, 0] + dx, 0, TILE - 1)] = MASK_RGB.astype(np.uint8)
    return Image.fromarray(img)


def caption(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, TILE, 14], fill=(0, 0, 0))
    d.text((3, 2), text, fill=(255, 255, 255))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tile", type=int, default=TILE, help="tile size in px (256 for the page, 512+ for slides)")
    args = ap.parse_args()
    globals()["TILE"] = args.tile
    out = args.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    main_dir = args.exp / "reference"
    results = {}
    for vdir in sorted(main_dir.iterdir()):
        if (vdir / "result.json").exists():
            results[vdir.name] = load(vdir)
    sequences = sorted({r["variant"]["sequence"] for r, _ in results.values()})
    sections, perf_rows, qa_blocks = [], [], []

    for sname in sequences:
        seq = Sequence(args.data / sname)
        ref_r, ref_m = results.get(f"{sname}__ref", (None, None))
        if ref_r is None or ref_r.get("status") != "ok":
            sections.append(f"<h2>{sname}</h2><p class='warn'>Reference run failed: {html.escape(str(ref_r and ref_r.get('error', ''))[:800])}</p>")
            continue
        ref_pts = ref_m["coords"]
        queries = list(ref_m["queries"])
        ref_masks = {q: ref_m["probs"][i][0] > 0.5 for i, q in enumerate(queries)}
        # Display frame per query: the reference view that sees most of the reference mask.
        size = 448
        rows_by_vf = {int(r["video_frame"]): (i, r) for i, r in enumerate(seq.rows)}
        cand = [int(f) for f in ref_m["video_frames"]]
        K = seq.K(size)
        clean = {}
        for vf in cand:
            i, r = rows_by_vf[vf]
            T = seq.T[i]
            did = seq.nearest_depth(int(r["timestamp_ns"]))
            clean[vf] = (T, K, render_depth(seq.depth_points(did), T, K, size, K[0, 0] / float(seq.depth[did]["fx"]) * 1.5))
        imgs = dict(zip(cand, seq.frames(cand, size)))
        body = [f"<h2 id='{sname}'>{sname}</h2>",
                f"<p class='muted'>Reference: {len(ref_r['video_frames'])} views, {ref_r['scene_points']:,} scene points "
                f"(5 cm), scene preparation {ref_r['prepare_s']:.2f} s, query median {np.median([q['wall_ms'] for q in ref_r['queries']]):.0f} ms, "
                f"peak {ref_r['peak_alloc_gib']:.1f} GiB. Magenta = predicted mask (top-scored proposal, sigmoid &gt; 0.5); the model labels 5 cm scene points, filled here along the observed depth surface (nearest point within 6 cm).</p>"]
        best_vf = {}
        for q in queries:
            m = ref_masks[q]
            counts = {vf: int(project_visible(ref_pts[m], *clean[vf], size)[2].sum()) if m.any() else 0 for vf in cand}
            best_vf[q] = max(counts, key=counts.get) if any(counts.values()) else cand[len(cand) // 2]

        # Reference: per query, best view + a second view + top-down.
        body.append("<h3>Reference results</h3><div class='grid'>")
        for qi, q in enumerate(queries):
            m = ref_masks[q]
            qr = ref_r["queries"][qi]
            vfs = [best_vf[q]]
            counts = {vf: int(project_visible(ref_pts[m], *clean[vf], size)[2].sum()) if m.any() else 0 for vf in cand}
            far = [vf for vf in sorted(counts, key=counts.get, reverse=True) if abs(vf - vfs[0]) > 60]
            if far:
                vfs.append(far[0])
            tiles = [caption(draw_mask(imgs[vf], ref_pts, m, *clean[vf]), f"frame {vf}") for vf in vfs]
            tiles.append(caption(top_down(ref_pts, ref_m["colours"], m), "top-down (z up)"))
            canvas = Image.new("RGB", (TILE * len(tiles), TILE))
            for i, t in enumerate(tiles):
                canvas.paste(t, (i * TILE, 0))
            fn = f"img/{sname}__refpanel__{qi}.jpg"
            canvas.save(out / fn, quality=85)
            body.append(f"<figure><img src='{fn}' loading='lazy'><figcaption><b>{html.escape(q)}</b> · score {qr['top_scores'][0]:.2f} "
                        f"(next {qr['top_scores'][1]:.2f}) · {int(m.sum())} points</figcaption></figure>")
        body.append("</div>")

        # Comparison groups.
        for title, names in GROUPS:
            body.append(f"<h3>{title}</h3><div class='scroll'><table class='cmp'><tr><th></th>" +
                        "".join(f"<th>{LABEL[n]}</th>" for n in names) + "</tr>")
            for qi, q in enumerate(queries):
                cells = []
                for n in names:
                    r, mm = results.get(f"{sname}__{n}", (None, None))
                    if r is None or r.get("status") != "ok" or mm is None:
                        cells.append(f"<td class='warn'>{'missing' if r is None else html.escape(r.get('status', ''))}</td>")
                        continue
                    k = list(mm["queries"]).index(q)
                    vm = mm["probs"][k][0] > 0.5
                    on_ref = transfer(mm["coords"], vm, ref_pts)
                    cons = iou(on_ref, ref_masks[q]) if n != "ref" else 1.0
                    vf = best_vf[q]
                    tile = draw_mask(imgs[vf], mm["coords"], vm, *clean[vf])
                    fn = f"img/{sname}__{n}__{qi}.jpg"
                    tile.save(out / fn, quality=82)
                    score = r["queries"][k]["top_scores"][0]
                    cells.append(f"<td><img src='{fn}' loading='lazy'><div class='muted'>score {score:.2f} · IoU vs ref "
                                 f"{'—' if n == 'ref' else f'{cons:.2f}'}</div></td>")
                body.append(f"<tr><th>{html.escape(q)}</th>{''.join(cells)}</tr>")
            body.append("</table></div>")
        sections.append("\n".join(body))

        for n in ["n8", "n16", "ref", "n64", "n96", "le336", "le640"]:
            r, _ = results.get(f"{sname}__{n}", (None, None))
            if r and r.get("status") == "ok":
                perf_rows.append((sname, LABEL[n], len(r["video_frames"]), r["variant"].get("long_edge", 448), r["scene_points"],
                                  r["prepare_s"], float(np.median([q["wall_ms"] for q in r["queries"]])), r["peak_alloc_gib"]))
            elif r:
                perf_rows.append((sname, LABEL[n], r["variant"].get("frames"), r["variant"].get("long_edge", 448), None, None, None, r.get("status")))
        if ref_r.get("qa"):
            qa_blocks.append((sname, ref_r["qa"]))

    def fmt(x, f="{:.2f}"):
        return "—" if x is None else (x if isinstance(x, str) else f.format(x))

    perf = "<table><tr><th>Scene</th><th>Variant</th><th>Views</th><th>Size</th><th>Scene points</th><th>Scene prep (s)</th><th>Query median (ms)</th><th>Peak GiB</th></tr>" + "".join(
        f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>{fmt(e, '{:,}')}</td><td>{fmt(f)}</td><td>{fmt(g, '{:.0f}')}</td><td>{fmt(h, '{:.1f}')}</td></tr>"
        for a, b, c, d, e, f, g, h in perf_rows) + "</table>"
    qa = "".join(f"<h3>{s}</h3><table><tr><th>Question</th><th>Answer</th><th>ms</th></tr>" + "".join(
        f"<tr><td>{html.escape(x['question'])}</td><td>{html.escape(str(x['answer']))}</td><td>{x['wall_ms']:.0f}</td></tr>" for x in qa_list) + "</table>"
        for s, qa_list in qa_blocks)
    run = json.loads((main_dir / "run.json").read_text())
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen-3D on Quest</title><style>
:root{{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--line:#e7e5e4;--card:#fff;--warn:#b91c1c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1c1917;--fg:#f5f5f4;--muted:#a8a29e;--line:#44403c;--card:#292524;--warn:#f87171}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}}main{{max-width:1400px;margin:0 auto;padding:24px 16px}}
h1{{font-size:22px}}h2{{font-size:19px;margin-top:40px;border-top:1px solid var(--line);padding-top:16px}}h3{{font-size:16px;margin:22px 0 8px}}
.muted{{color:var(--muted);font-size:13px}}.warn{{color:var(--warn)}}table{{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}}
td,th{{border:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}}.cmp img{{width:{TILE}px;display:block}}
.scroll{{overflow-x:auto}}.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax({TILE*3}px,1fr));gap:12px}}
figure{{margin:0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px}}figure img{{width:100%;display:block}}
figcaption{{font-size:13px;margin-top:4px}}</style></head><body><main>
<h1>Qwen-3D grounding and QA on Quest 3 recordings</h1>
<p class="muted">Model: Qwen-3D 3B (katefgroup/Qwen-3D @ ef8107c), BF16, {html.escape(run['gpu'])}, torch {run['torch']} / CUDA {run['cuda']}.
Data: quest3-stereo-rgbd v0.1 (left camera, Meta depth reprojected into each view, scene cloud fused from that depth).
No ground truth exists: images are qualitative; "IoU vs ref" is agreement with the reference run, not accuracy.</p>
<p>{" · ".join(f"<a href='#{s}'>{s}</a>" for s in sequences)} · <a href='#perf'>speed</a> · <a href='#qa'>QA</a></p>
{''.join(sections)}
<h2 id="perf">Speed and memory</h2><p class="muted">Scene preparation = visual features of all views, once per scene; query = one grounding request on the prepared scene.</p>{perf}
<h2 id="qa">Spatial QA (reference scenes)</h2>{qa}
</main></body></html>"""
    (out / "index.html").write_text(page)
    print("report", out / "index.html")


if __name__ == "__main__":
    main()
