"""The annotated image: send frames to a running server and check every picture it returns.

    python -m evaluation.annotated send GT_JSON IMAGE_DIR OUT_FOLDER FRAMES [URL]
    python -m evaluation.annotated check OUT_FOLDER

send takes FRAMES evenly spaced images of GT_JSON and posts each one with every category labelled in it as the prompt,
to SAM 3. Every fifth frame also goes resized to each of SIZES. It writes OUT_FOLDER/requests.json.
check reads what the server stored for every request (the upload, the response and the full masks), so it runs on the
server's machine. It writes OUT_FOLDER/checks.json and prints the summary.
"""

import base64
import functools
import io
import json
import sys
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

from server import segment as seg

METHODS = ("sam3",)
SIZES = [(320, 240), (730, 530), (1280, 960), (2560, 1920)]  # width, height
RESIZED_EVERY = 5
RIM = 2  # a badge lies within its radius and this many pixels of its centre
NUMBERS = range(1, 100)  # the numbers a badge is read against
MARGIN = 2  # pixels kept away from outlines, badges and the ends of a tint, where JPEG smears colours into each other
BLOCK = 17  # JPEG codes blocks of 16 x 16 pixels: farther than this from a change, the picture is not affected by it
# mean difference in grey levels (0 to 255) that still counts as a match. Each is under half the smallest difference
# between two palette tints (12.8) or two badges (9.4 at the radii 9, 10 and 18 that SIZES give), so a match with one
# excludes all the others. At radii 11 to 17 two badges differ by as little as 6.4: there the number check tells them apart
# The tint tolerance was set on SUN RGB-D and the chair example. On small or textured regions of other pictures JPEG alone
# moves the blend by up to 9.8: a correct picture can fail "tint" there (29 of 9,467 answers to other pictures, 2026-10-11)
TINT_TOL = 6.0
BADGE_TOL = 4.5
ONE_DIGIT = (0.2, 0.8)  # a two-digit number shows one digit only: at most this share of one is visible, at least that of the other
RESAMPLES = 5000  # of the frames, for the interval of a readability share


def pen(rad):
    """Font scale and line thickness of a badge of radius rad, as render() draws it: full size at radius 18."""
    return 0.8 * rad / 18, max(1, round(rad / 9))


@functools.lru_cache(None)
def disc(rad):
    """The pixels of a badge of radius rad, the disc and its ring, on a patch with the centre of the badge in the middle."""
    patch = np.zeros((2 * (rad + RIM) + 1, 2 * (rad + RIM) + 1), np.uint8)
    cv2.circle(patch, (rad + RIM, rad + RIM), rad, 1, -1)
    cv2.circle(patch, (rad + RIM, rad + RIM), rad, 1, pen(rad)[1])
    return patch > 0


def whole(i):
    """A badge that neither the image border cuts nor a later badge covers."""
    return i["badge_cut"] == 0 and i["badge_hidden"] == 0


# name: (what must hold, where it applies, the test). The first three are per response, the others per instance
CHECKS = {
    "size": ("picture and label PNG have the size of the upload", lambda r: True, lambda r: r["size_ok"]),
    "label": ("label PNG equals the stored masks, the smaller mask on top", lambda r: r["size_ok"], lambda r: r["label_ok"]),
    "background": (
        f"background more than {BLOCK} px from everything painted is identical to a plain quality-90 re-encode of the upload",
        lambda r: r["size_ok"] and r["background"]["far_px"],
        lambda r: r["background"]["far_px_wrong"] == 0,
    ),
    "tint_exact": (
        f"tint more than {BLOCK} px from outlines and badges is identical to the re-encoded 50/50 blend with the colour of the id",
        lambda i: i["deep_px"],
        lambda i: i["deep_px_wrong"] == 0,
    ),
    "tint": (
        f"tint more than {MARGIN} px from outlines, badges and its own ends is that blend within {TINT_TOL} grey levels",
        lambda i: i["tint_px"] >= 50,
        lambda i: i["tint_diff"] <= TINT_TOL,
    ),
    "tint_colour": (
        "measured tint is nearest to the palette colour of the id",
        lambda i: i["once_px"] >= 50,
        lambda i: i["tint_colour"] == (i["instance_id"] - 1) % len(seg.PALETTE),
    ),
    "outline": (
        "outline is nearer to the palette colour of the id than to the tint",
        lambda i: i["outline_px"] >= 20,
        lambda i: i["outline_diff"] < i["outline_diff_tint"],
    ),
    "outline_width": (
        "two pixels beside the outline path the picture is nearer to the tint or the upload than to the palette colour",
        lambda i: i["beside_px"] >= 20,
        lambda i: i["beside_diff"] < i["beside_diff_colour"],
    ),
    "badge": (
        f"painting the badge of the id where badges() puts it changes a whole badge by at most {BADGE_TOL} grey levels",
        whole,
        lambda i: i["badge_diff"] <= BADGE_TOL,
    ),
    "badge_number": (f"whole badge reads as its own id among 1 to {NUMBERS[-1]}", whole, lambda i: i["badge_read"] == i["instance_id"]),
}
PER_RESPONSE = ("size", "label", "background")

# what makes a number hard to read or to pick: (what it is, the test on one checked instance)
READABILITY = [
    ("anchor closer than two badge radii to another", lambda i: i["anchor_gap"] is not None and i["anchor_gap"] < 2 * i["radius"]),
    ("badge partly covered by a later badge", lambda i: i["badge_hidden"] > 0),
    ("badge half or more covered", lambda i: i["badge_hidden"] >= 0.5),
    ("badge cut by the image border", lambda i: i["badge_cut"] > 0),
    ("no pixel of the number visible", lambda i: max(i["digits_seen"]) == 0),
    ("a digit more than half hidden", lambda i: min(i["digits_seen"]) < 0.5),
    (
        f"two-digit number that shows one digit only (one at most {ONE_DIGIT[0]:.0%} visible, the other at least {ONE_DIGIT[1]:.0%})",
        lambda i: len(i["digits_seen"]) == 2 and min(i["digits_seen"]) <= ONE_DIGIT[0] and max(i["digits_seen"]) >= ONE_DIGIT[1],
    ),
    (f"even a matcher that knows the badges of 1 to {NUMBERS[-1]} reads another number or none", lambda i: i["badge_read"] != i["instance_id"]),
    ("badge larger than the mask", lambda i: i["area_px"] < i["badge_px"]),
    ("badge wider or taller than the box", lambda i: min(i["box_wh"]) < 2 * i["radius"]),
    ("badge a quarter of the mask or more", lambda i: i["area_px"] <= 4 * i["badge_px"]),
    ("label PNG at the anchor holds another instance", lambda i: i["label_at_anchor"] != i["instance_id"]),
    ("within 3 px of an instance tinted in the same colour", lambda i: i["same_colour_near"]),
    ("number not at anchor_px", lambda i: i["moved_px"] > 0),
    ("centre of the number outside its own mask", lambda i: not i["centre_on_mask"]),
    ("label PNG under the centre of the number holds another instance", lambda i: i["label_at_centre"] not in (0, i["instance_id"])),
]


def colour(instance_id):
    return np.array(seg.PALETTE[(instance_id - 1) % len(seg.PALETTE)], np.float32)


def write(patch, n, digits, white, rad):
    """Write the first `digits` digits of the number n on a badge patch of radius rad, where render() writes the number."""
    (scale, thick), half = pen(rad), rad + RIM
    (tw, th), _ = cv2.getTextSize(str(n), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    return cv2.putText(patch, str(n)[:digits], (half - tw // 2, half + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, white, thick, cv2.LINE_AA)


@functools.lru_cache(None)
def badge(n, rad):
    """The badge of instance n with radius rad as render() draws it, on a patch with the centre of the badge in the middle."""
    patch = np.zeros((*disc(rad).shape, 3), np.uint8)
    cv2.circle(patch, (rad + RIM, rad + RIM), rad, (0, 0, 0), -1)
    cv2.circle(patch, (rad + RIM, rad + RIM), rad, (255, 255, 255), pen(rad)[1])
    return write(patch, n, None, (255, 255, 255), rad).astype(np.int16)


@functools.lru_cache(None)
def digits(n, rad):
    """One mask per digit of n: the pixels of a badge patch of radius rad that this digit turns more white than black."""
    upto = [write(np.zeros(disc(rad).shape, np.uint8), n, d, 255, rad) > 127 for d in range(len(str(n)) + 1)]
    return [b & ~a for a, b in zip(upto, upto[1:])]


def window(x, y, h, w, rad):
    """Slices of the image and of a badge patch for the badge of radius rad at (x, y), cut at the image border."""
    half = rad + RIM
    y0, y1, x0, x1 = max(0, y - half), min(h, y + half + 1), max(0, x - half), min(w, x + half + 1)
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 - y + half, y1 - y + half), slice(x0 - x + half, x1 - x + half))


def grow(region, px):
    return cv2.dilate(region.astype(np.uint8), np.ones((2 * px + 1, 2 * px + 1), np.uint8)) > 0


def mean_diff(a, b, region):
    return float(np.abs(a[region].astype(np.int16) - b[region]).mean()) if region.any() else None


def check(rgb, body, masks):
    """Measurements of one response against the uploaded image (RGB array) and its full masks ([N, H, W] bool)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    recs = body["instances"]
    ann = cv2.imdecode(np.frombuffer(base64.b64decode(body["annotated_jpg_b64"]), np.uint8), cv2.IMREAD_COLOR)
    png = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["label_png_b64"]))))
    out = {"size_ok": ann.shape == bgr.shape and png.shape == (h, w) and (body["image_width"], body["image_height"]) == (w, h)}
    if not out["size_ok"]:
        return out

    # what render() should have painted: tints and labels with the larger mask first, badges in id order where badges() puts them
    spots, rad = seg.badges(recs, (w, h))
    dot = disc(rad)
    tinted, label, line, rim, cover, top = bgr.copy(), *np.zeros((5, h, w), np.uint8)
    for i in np.argsort([-r["area_px"] for r in recs], kind="stable"):
        k, m = recs[i]["instance_id"], masks[i].astype(np.uint8)
        tinted[masks[i]] = (0.5 * tinted[masks[i]] + 0.5 * colour(k)).astype(np.uint8)
        label[masks[i]] = k
        cv2.drawContours(line, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, k, 1)  # the path of its outline
        rim |= m ^ cv2.erode(m, np.ones((3, 3), np.uint8))  # where its tint ends: unlike the outline, also around holes
        cover += m
    pasted = ann.copy()  # the server's picture with every badge painted over as it should be
    for r, spot in zip(recs, spots):
        im, pa = window(*spot, h, w, rad)
        top[im][dot[pa]] = r["instance_id"]
        pasted[im][dot[pa]] = badge(r["instance_id"], rad)[pa][dot[pa]]
    out["label_ok"] = bool(np.array_equal(png, label))

    # the upload, the tinted upload and the painted-over picture after the same JPEG step as the server's picture. Where the
    # server drew the right badge, painting it over changes next to nothing. Comparing with the badge as drawn would not do:
    # on a badge of half size JPEG alone makes up to 7 grey levels
    plain, blended, pasted = (cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_COLOR) for x in (bgr, tinted, pasted))
    drawn = grow(line, 2) | (top > 0)  # outlines (the path and a pixel on each side, and one more to be safe) and badges
    clean, deep = ~grow(drawn | (rim > 0), MARGIN), ~grow(drawn, BLOCK)
    near, far = ~grow(drawn | (cover > 0), MARGIN), ~grow(drawn | (cover > 0), BLOCK)
    out["background"] = {
        "near_px": int(near.sum()), "near_diff": mean_diff(ann, bgr, near), "near_diff_plain": mean_diff(plain, bgr, near),
        "far_px": int(far.sum()), "far_px_wrong": int((ann[far] != plain[far]).any(-1).sum()),
    }  # fmt: skip

    anchors = np.array([r["anchor_px"] for r in recs], float).reshape(-1, 2)
    out["instances"] = []
    for i, r in enumerate(recs):
        k = r["instance_id"]
        (x, y), (ax, ay) = spots[i], r["anchor_px"]
        flat = np.broadcast_to(colour(k), ann.shape)
        region = (png == k) & clean
        once = region & (cover == 1)
        inside = (png == k) & deep
        tint = (2.0 * ann[once] - bgr[once]).mean(0) if once.any() else None  # the colour blended in, if the blend is 50/50
        own = line == k
        other = (top > 0) | (line > 0) & ~own  # the badges and the outline paths of the other instances
        edge = own & (png == k) & (cover == 1) & ~grow(other, MARGIN)  # its outline, clear of the others
        # the ring two pixels from its outline path, where the upload or only its own tint shows: an outline as render()
        # draws it covers the path and one pixel on each side, a thicker one reaches this ring
        beside = grow(own, 2) & ~grow(own, 1) & ((cover == 0) | (png == k) & (cover == 1)) & ~grow(other, 2 + MARGIN)
        im, pa = window(x, y, h, w, rad)
        seen = dot[pa] & (top[im] == k)  # the part of the badge that no later badge covers
        diffs = np.array([np.abs(ann[im][seen] - badge(n, rad)[pa][seen]).mean() for n in NUMBERS]) if seen.any() else None
        gaps = np.delete(np.hypot(*(anchors - anchors[i]).T), i)
        twins = [m for m, o in zip(masks, recs) if o is not r and (o["instance_id"] - k) % len(seg.PALETTE) == 0]
        out["instances"].append({
            "instance_id": k, "area_px": r["area_px"], "box_wh": r["bbox_xywh"][2:],
            "deep_px": int(inside.sum()), "deep_px_wrong": int((ann[inside] != blended[inside]).any(-1).sum()),
            "tint_px": int(region.sum()), "tint_diff": mean_diff(ann, tinted, region),
            "once_px": int(once.sum()), "tint_colour": None if tint is None else int(np.abs(np.array(seg.PALETTE) - tint).sum(1).argmin()),
            "outline_px": int(edge.sum()), "outline_diff": mean_diff(ann, flat, edge), "outline_diff_tint": mean_diff(ann, tinted, edge),
            "beside_px": int(beside.sum()), "beside_diff": mean_diff(ann, tinted, beside), "beside_diff_colour": mean_diff(ann, flat, beside),
            "radius": rad, "badge_px": int(dot.sum()),
            "badge_cut": 1 - float(dot[pa].sum()) / int(dot.sum()), "badge_hidden": float((dot[pa] & ~seen).sum()) / int(dot.sum()),
            "digits_seen": [float((d[pa] & seen).sum()) / int(d.sum()) for d in digits(k, rad)],  # the share of each digit that shows
            "badge_diff": mean_diff(ann[im], pasted[im], seen),
            # no number is read where several fit equally well: with only ring left, 1 to 9 all do
            "badge_read": None if diffs is None or (diffs == diffs.min()).sum() > 1 else NUMBERS[int(diffs.argmin())],
            "anchor_gap": float(gaps.min()) if len(gaps) else None,
            "label_at_anchor": int(png[ay, ax]),
            # the number is not always at the anchor: how far it is from it, and what lies under its centre
            "moved_px": float(np.hypot(x - ax, y - ay)), "centre_on_mask": bool(masks[i][y, x]), "label_at_centre": int(png[y, x]),
            "same_colour_near": bool(twins and (grow(masks[i], 3) & np.any(twins, 0)).any()),
        })  # fmt: skip
    return out


def failed(checked):
    """Names of the checks that one checked response fails."""
    items = lambda name: [checked] if name in PER_RESPONSE else checked.get("instances", [])
    return {name for name, (_, applies, test) in CHECKS.items() if any(applies(x) and not test(x) for x in items(name))}


def stored(request_id):
    """(rgb, body, masks) of one answered request, from the server's results folder."""
    folder = seg.DATA / "results" / request_id
    body = json.loads((folder / "response.json").read_text())
    rgb = np.asarray(Image.open(next(folder.glob("request.*"))).convert("RGB"))
    masks = [mask_util.decode(r["segmentation"]) for r in json.loads((folder / "records.json").read_text())]
    return rgb, body, np.array(masks, bool).reshape(-1, *rgb.shape[:2])


def send(gt_json, image_dir, out, frames, url):
    gt = json.loads(Path(gt_json).read_text())
    names = {c["id"]: c["name"] for c in gt["categories"]}
    prompts = {}
    for a in gt["annotations"]:
        prompts.setdefault(a["image_id"], set()).add(names[a["category_id"]])
    images = sorted((im for im in gt["images"] if im["id"] in prompts), key=lambda im: im["id"])
    rows = []
    with httpx.Client(timeout=300) as client:
        for n, i in enumerate(np.linspace(0, len(images) - 1, min(frames, len(images))).round().astype(int)):
            im = images[i]
            raw = (Path(image_dir) / im["file_name"]).read_bytes()
            versions = [("as captured", raw)]
            if n % RESIZED_EVERY == 0:
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                for w, h in SIZES:  # the aspect ratio is not kept: the frame is stretched to the size
                    resized = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA if w < bgr.shape[1] else cv2.INTER_CUBIC)
                    versions.append((f"{w}x{h}", cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()))
            for size, data in versions:
                for prompt in sorted(prompts[im["id"]]):
                    for method in METHODS:
                        form = {"prompt": prompt, "method": method}
                        body = client.post(url + "/v1/segment", files={"image": ("frame", data)}, data=form).json()
                        assert not body["error_code"], body
                        row = {"request_id": body["request_id"], "image_id": im["id"], "file_name": im["file_name"]}
                        rows.append({**row, "size": size, "prompt": prompt, "config": body["config"]})
            print(f"{n + 1} frames, {len(rows)} requests", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "requests.json").write_text(json.dumps(rows))


def interval(hits, sizes):
    """95% interval, in percent, of sum(hits) / sum(sizes) when the frames (one entry each) are drawn again with replacement.

    Frames are drawn, not instances: the instances of one frame are not independent of each other.
    """
    draw = np.random.default_rng(0).integers(0, len(hits), (RESAMPLES, len(hits)))
    return np.percentile(100 * hits[draw].sum(1) / np.maximum(sizes[draw].sum(1), 1), [2.5, 97.5])


def summary(rows):
    """The checks and what was measured: first over all responses, then per image size and config with the readability numbers."""
    order = lambda g: (int(g[0].split("x")[0]) if "x" in g[0] else 0, g[1])
    groups = [("all sizes and configs", rows)]
    for size, config in sorted({(r["size"], r["config"]) for r in rows}, key=order):
        groups.append((f"{size}, {config}", [r for r in rows if (r["size"], r["config"]) == (size, config)]))
    lines = []
    for title, group in groups:
        frames = {}
        for r in group:
            frames.setdefault(r["image_id"], []).extend(r.get("instances", []))
        inst = [i for found in frames.values() for i in found]
        lines.append(
            f"{title}: {len(group)} responses for {len(frames)} frames, {len(inst)} instances,"
            f" {sum(1 for r in group if not r.get('instances'))} responses without an instance,"
            f" {sum(1 for r in group if failed(r))} responses failing a check"
        )
        for name, (text, applies, test) in CHECKS.items():
            items = [x for x in (group if name in PER_RESPONSE else inst) if applies(x)]
            bad = [r["request_id"] for r in group if name in failed(r)]
            lines.append(f"  {text}: {sum(1 for x in items if test(x))} of {len(items)}" + (f"; failed in {', '.join(bad[:5])}" if bad else ""))
        mean = lambda values: float(np.mean(values)) if values else 0.0
        top = lambda key, name: max((i[key] for i in inst if CHECKS[name][1](i)), default=0.0)
        bg = [r["background"] for r in group if "background" in r]
        lines += [
            f"  compared exactly: {sum(b['far_px'] for b in bg)} background pixels, {sum(b['far_px_wrong'] for b in bg)} differ;"
            f" {sum(i['deep_px'] for i in inst)} tinted pixels, {sum(i['deep_px_wrong'] for i in inst)} differ",
            f"  background more than {2 + MARGIN} px from outline paths and {MARGIN} px from tints and badges differs from the upload by"
            f" {mean([b['near_diff'] for b in bg if b['near_px']]):.2f} grey levels on average, a plain re-encode by"
            f" {mean([b['near_diff_plain'] for b in bg if b['near_px']]):.2f}",
            f"  largest differences where a tolerance applies: tint {top('tint_diff', 'tint'):.2f} (allowed {TINT_TOL}),"
            f" whole badge {top('badge_diff', 'badge'):.2f} (allowed {BADGE_TOL})",
            f"  no check reaches the tint of {sum(1 for i in inst if i['tint_px'] < 50 and not i['deep_px'])} of {len(inst)} instances"
            f" (under 50 clean pixels and none compared exactly); {sum(1 for i in inst if whole(i))} badges are whole",
        ]
        if group is rows:
            continue
        lines.append("  readability, share of instances [95% interval, frames drawn again] (count):")
        sizes = np.array([len(found) for found in frames.values()])
        for text, test in READABILITY:
            hits = np.array([sum(1 for i in found if test(i)) for found in frames.values()])
            # drawing the frames again says nothing about a single frame, or about a count of none or all
            known = len(frames) > 1 and 0 < hits.sum() < sizes.sum()
            span = " [{:.1f}, {:.1f}]".format(*interval(hits, sizes)) if known else ""
            lines.append(f"    {text}: {100 * hits.sum() / max(1, sizes.sum()):.1f}%{span} ({hits.sum()} of {sizes.sum()})")
        moved = [i["moved_px"] for i in inst if i["moved_px"] > 0]
        far = f"{np.median(moved):.1f} px in the median, {max(moved):.1f} px at most" if moved else "none"
        radii = ", ".join(str(v) for v in sorted({i["radius"] for i in inst}))
        lines.append(f"    badge radius {radii} px; distance from anchor_px of the numbers not drawn there: {far}")
    return "\n".join(lines)


if __name__ == "__main__":
    out = Path(sys.argv[2] if sys.argv[1] == "check" else sys.argv[4])
    if sys.argv[1] == "send":
        send(sys.argv[2], sys.argv[3], out, int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else "http://127.0.0.1:8000")
    else:
        rows = json.loads((out / "requests.json").read_text())
        for row in rows:
            row.update(check(*stored(row["request_id"])))
        (out / "checks.json").write_text(json.dumps(rows))
        print(summary(rows))
