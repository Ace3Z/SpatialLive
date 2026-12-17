"""The identifier: prove on real frames that instance_id keeps the rules of server/segment.py (records).

    python -m evaluation.identifiers send GT_JSON IMAGE_DIR OUT_DIR
    python -m evaluation.identifiers report OUT_DIR RESULTS_DIR [PREDICTIONS_FOLDER ...]

send posts the chair example and every 6th image of GT_JSON to the server at SEG_URL (default http://127.0.0.1:8000),
with SAM 3: every category labelled in the image and one that is not, each request twice, then the labelled
categories once more on a cropped and on a shrunk copy of the image. It writes OUT_DIR/requests.jsonl.
report reads what the server stored for these requests under RESULTS_DIR, checks the rules, compares the answers with
the offline exports, prints the numbers and writes OUT_DIR/report.json and the pictures in OUT_DIR/examples/.
"""

import base64
import io
import json
import os
import re
import sys
import time
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

from server import segment
from server.app import MAX_INSTANCES, clean

CHAIR = Path(__file__).resolve().parents[1] / "unity/Assets/Resources/Capture/Chair/request.bytes"  # the chair frame (JPEG) of the Quest app
CHAIR_PROMPTS = (("chair", True), ("table", True), ("toilet", False))  # prompt, and whether it is in the picture
EVERY = 6  # of the 922 SUN RGB-D validation images this takes 154
METHODS = ("sam3",)
MATCH_IOU = 0.5  # two masks that overlap more are the same object, as in the server's duplicate removal
NUMBER_RULE = "the number on the annotated image is the id"
EXPORT_KEYS = ["instance_id", "prompt", "score", "bbox_xywh", "area_px", "color", "color_top2", "color_rgb", "segmentation"]
STATES = (  # what is left to see of a number on the annotated image
    "fully visible",
    "partly hidden by the image border", "partly hidden by a later badge",
    "one of two digits hidden by the image border", "one of two digits hidden by a later badge",
    "hidden by the image border", "hidden by a later badge",
)  # fmt: skip
UNREADABLE = STATES[3:]  # a person reads another number, or none
GROUPS = {"first": "frames as sent", "crop": "changed frames", "resize": "changed frames"}  # a second answer repeats the first


def decode(b64, mode="L"):
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))).convert(mode))


def check(body, stored):
    """Names of the identifier rules that one answer breaks. `stored` is its records.json: the same records with their masks."""
    recs = body["instances"]
    label = decode(body["label_png_b64"])
    masks = [mask_util.decode(s["segmentation"]).astype(bool) for s in stored]
    area = np.zeros(256, int)  # by label value
    area[1 : len(masks) + 1] = [m.sum() for m in masks]
    depth, smallest = np.zeros(label.shape, int), np.full(label.shape, np.inf)  # per pixel: masks over it, area of the smallest
    for m, a in zip(masks, area[1:]):
        depth += m
        smallest[m] = np.minimum(smallest[m], a)
    rules = {
        "ids are 1..N": [r["instance_id"] for r in recs] == list(range(1, len(recs) + 1)),
        f"at most {MAX_INSTANCES} instances": len(recs) <= MAX_INSTANCES,
        "the score never rises with the id": all(a["score"] >= b["score"] for a, b in zip(recs, recs[1:])),
        "every score is above score_thr": all(r["score"] > body["score_thr"] for r in recs),
        "a label value is 0 or an id": label.max() <= len(recs),
        "the label pixels of an id lie inside its own mask": not any(((label == i + 1) & ~m).any() for i, m in enumerate(masks)),
        "the non-zero label pixels are the union of the masks": ((label > 0) == (depth > 0)).all(),
        "an overlap shows the smaller mask": (area[label] == smallest)[depth > 1].all(),
        "the stored records are the response instances": [{k: v for k, v in s.items() if k != "segmentation"} for s in stored] == recs,
        "a stored mask has the box and area of its record": all(
            a == r["area_px"] and list(mask_util.toBbox(s["segmentation"])) == r["bbox_xywh"] for a, s, r in zip(area[1:], stored, recs)
        ),
    }
    return [name for name, kept in rules.items() if not kept]


def stroke(rad):
    """Line width of the ring and the digits of a badge of radius `rad`, as server.segment.render draws them."""
    return max(1, round(rad / 9))


@lru_cache
def templates(rad):
    """The numbers 1 to 50 as server.segment.render draws them with radius `rad`, on the pixels around the place of a number:
    the badge (ring and number, white on black), the ink of the number, the ink of its first digit, and the pixels a badge paints."""
    side, centre, scale, thick = 2 * rad + 3, rad + 1, 0.8 * rad / 18, stroke(rad)
    ring = cv2.circle(np.zeros((side, side), np.uint8), (centre, centre), rad, 255, thick)
    number, first = np.zeros((2, MAX_INSTANCES, side, side), np.uint8)
    for i in range(MAX_INSTANCES):
        (tw, th), _ = cv2.getTextSize(str(i + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        for img, digits in ((number[i], str(i + 1)), (first[i], str(i + 1)[0])):
            cv2.putText(img, digits, (centre - tw // 2, centre + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thick, cv2.LINE_AA)
    return np.maximum(number, ring).astype(np.float32), number > 127, first > 127, cv2.circle(ring.copy(), (centre, centre), rad, 255, -1) > 0


def read_numbers(annotated, recs):
    """(number, state) for the badge of every instance in the grey annotated image, read at the place and with the radius
    that server.segment.badges gives.

    The state, one of STATES, says how much of the number a person can see: the part inside the image and not under the
    badge of a later instance, which is drawn on top. A digit counts as hidden when less than half of its ink shows.
    The cause is the border if the border alone hides that much.
    The number is the one whose badge fits the visible pixels best (the id itself if it fits as well as any other),
    and 0 if no digit shows.
    """
    h, w = annotated.shape
    spots, rad = segment.badges(recs, (w, h))
    grey = np.pad(annotated.astype(np.float32), rad + 1)
    yy, xx = np.mgrid[-rad - 1 : rad + 2, -rad - 1 : rad + 2]
    badge, ink, first, painted = templates(rad)
    rim = np.pad(painted, 1)  # no badge paints farther than rad + 1 from its place
    out = []
    for i, (r, (x, y)) in enumerate(zip(recs, spots)):
        n = r["instance_id"] - 1
        covered = lambda cx, cy: rim[(y + yy - cy).clip(-rad - 2, rad + 2) + rad + 2, (x + xx - cx).clip(-rad - 2, rad + 2) + rad + 2]  # by the disc and ring of a badge at cx, cy
        in_image = painted & (x + xx >= 0) & (x + xx < w) & (y + yy >= 0) & (y + yy < h)
        free = in_image.copy()
        for later in spots[i + 1 :]:
            free &= ~covered(*later)
        digits = [ink[n] & first[n], ink[n] & ~first[n]] if n >= 9 else [ink[n]]

        def left(seen):  # 0 the whole number, 1 every digit but not all of it, 2 one of two digits, 3 no digit
            share = [(d & seen).sum() / d.sum() for d in digits]
            gone = sum(v < 0.5 for v in share)  # a digit counts as hidden when less than half of its ink shows
            return 0 if min(share) == 1 else 1 if not gone else 2 if gone < len(share) else 3

        kind = left(free)
        number = 0
        if kind < 3:
            misfit = np.abs(badge - grey[y : y + 2 * rad + 3, x : x + 2 * rad + 3])[:, free].mean(1)
            number = n + 1 if misfit[n] <= misfit.min() else 1 + int(misfit.argmin())
        out.append((number, STATES[kind and 2 * kind - (left(in_image) == kind)]))
    return out


def diff(a, b, keys):
    """Which of `keys` differ between two lists of records; ["count"] if the lists differ in length."""
    return ["count"] if len(a) != len(b) else [k for k in keys if [r[k] for r in a] != [r[k] for r in b]]


def live_cut(group, meta):
    """What the live server returns of one image and category of an export: score above the live threshold, at most 50."""
    return sorted((p for p in group if p["score"] > meta["live_score_thr"]), key=lambda p: p["instance_id"])[: meta["live_max_instances"]]


def well_formed(request_id):
    """A request id is a real UTC second and six hex digits, like 20261011T123250Z-87df03."""
    try:
        time.strptime(request_id[:16], "%Y%m%dT%H%M%SZ")
    except ValueError:
        return False
    return re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", request_id) is not None


def same_objects(a, b):
    """(id in a, id in b) for every mask of `a` that has a mask in `b` with IoU above MATCH_IOU. Masks are RLE, in id order."""
    if not a or not b:
        return []
    return [(i + 1, int(row.argmax()) + 1) for i, row in enumerate(mask_util.iou(a, b, [0] * len(b))) if row.max() > MATCH_IOU]


def variants(raw):
    """Two small changes of a frame, as PNG so that nothing else changes: 5% cut off at the left and top, and shrunk to 90%."""
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = image.size
    out = {}
    for name, changed in (("crop", image.crop((w // 20, h // 20, w, h))), ("resize", image.resize((w * 9 // 10, h * 9 // 10), Image.LANCZOS))):
        png = io.BytesIO()
        changed.save(png, format="PNG")
        out[name] = png.getvalue()
    return out


def back(masks, variant, w, h):
    """RLE masks of a frame changed by variants(), put back on the pixel grid of the original frame (w x h)."""
    out = []
    for m in masks:
        m = mask_util.decode(m)
        m = np.pad(m, ((h // 20, 0), (w // 20, 0))) if variant == "crop" else cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        out.append(mask_util.encode(np.asfortranarray(m)))
    return out


def plan(gt):
    """(image id, file name, [(category id, prompt, labelled in the image)]) for every 6th image: its labelled categories and one other."""
    names = {c["id"]: clean(c["name"]) for c in gt["categories"]}
    labelled = {}
    for a in gt["annotations"]:
        labelled.setdefault(a["image_id"], set()).add(a["category_id"])
    frames = []
    for i, im in enumerate(sorted(gt["images"], key=lambda im: im["id"])[::EVERY]):
        here = sorted(labelled.get(im["id"], ()))
        others = [c for c in names if c not in here]
        other = others[i % len(others)]  # a different one from frame to frame
        frames.append((im["id"], im["file_name"], [(c, names[c], True) for c in here] + [(other, names[other], False)]))
    return frames


def send(client, gt_json, image_dir, out_dir):
    """Post every request and write one line per answer to OUT_DIR/requests.jsonl."""
    frames = [(0, CHAIR, [(0, p, there) for p, there in CHAIR_PROMPTS])]  # image id 0: not in any ground truth
    frames += [(i, Path(image_dir) / name, prompts) for i, name, prompts in plan(json.loads(Path(gt_json).read_text()))]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "requests.jsonl", "w") as log:
        for n, (image_id, path, prompts) in enumerate(frames):
            raw = path.read_bytes()
            # the whole frame is asked before it is asked again, so other prompts and the other model run in between
            for variant, data in {"first": raw, "second": raw, **variants(raw)}.items():
                for method in METHODS:
                    for category_id, prompt, labelled in prompts:
                        if labelled or variant in ("first", "second"):
                            r = client.post("/v1/segment", files={"image": (path.name, data)}, data={"prompt": prompt, "method": method})
                            r.raise_for_status()
                            body = r.json()
                            replay = client.get(f"/v1/results/{body['request_id']}").json()
                            log.write(json.dumps({
                                "image_id": image_id, "file": str(path), "category_id": category_id, "prompt": prompt, "labelled": labelled,
                                "method": method, "variant": variant, "request_id": body["request_id"],
                                "replayed": body["cached"] is False and replay == {**body, "cached": True},
                            }) + "\n")  # fmt: skip
            if n % 20 == 0:
                print(f"{n + 1}/{len(frames)} frames sent", flush=True)


def load(results, e):
    folder = Path(results) / e["request_id"]
    return json.loads((folder / "response.json").read_text()), json.loads((folder / "records.json").read_text())


def stack(rows):
    """Pictures of different widths under each other, on white."""
    width = max(r.shape[1] for r in rows)
    return np.vstack([cv2.copyMakeBorder(r, 0, 12, 0, width - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows])


def picture(results, e, caption, show=()):
    """One stored answer as a picture: the annotated image, the label image in false colour, the table of id, score and box.

    `show` maps ids to a note. Their rows come first in the table and their badges follow below, enlarged five times.
    """
    show = dict(show)
    body = load(results, e)[0]
    annotated = np.ascontiguousarray(decode(body["annotated_jpg_b64"], "RGB")[:, :, ::-1])
    colours = np.array([(0, 0, 0)] + [segment.PALETTE[i % len(segment.PALETTE)] for i in range(255)], np.uint8)  # BGR by label value, as on the annotated image
    table = np.full((len(annotated), 400, 3), 255, np.uint8)
    text = lambda img, s, x, y: cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    text(table, "id    score     box x, y, width, height", 34, 22)
    rows = (len(table) - 60) // 22
    listed = sorted(body["instances"], key=lambda r: r["instance_id"] not in show)  # the shown ids, then the others, each by id
    for i, r in enumerate(listed[:rows]):
        y = 48 + 22 * i
        cv2.rectangle(table, (10, y - 13), (26, y + 3), colours[r["instance_id"]].tolist(), -1)
        text(table, str(r["instance_id"]), 34, y)
        text(table, f"{r['score']:.4f}", 78, y)
        text(table, ", ".join(map(str, r["bbox_xywh"])), 162, y)
    if len(listed) > rows:
        text(table, f"and {len(listed) - rows} more", 34, 48 + 22 * rows)
    if not listed:
        text(table, "no instance", 34, 48)
    out = np.hstack([annotated, colours[decode(body["label_png_b64"])], table])
    head = np.full((62, out.shape[1], 3), 255, np.uint8)
    text(head, caption, 8, 22)
    text(head, f"request {body['request_id']}, {body['config']}, prompt '{body['prompt']}', score_thr {body['score_thr']}, {len(body['instances'])} instances, {body['image_width']} x {body['image_height']} px", 8, 44)
    around = cv2.copyMakeBorder(annotated, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(255, 0, 255))  # magenta: outside the image
    tiles = []
    for r, (x, y) in zip(body["instances"], segment.badges(body["instances"], (body["image_width"], body["image_height"]))[0]):
        if r["instance_id"] in show and len(tiles) < 4:
            badge = cv2.resize(around[y : y + 61, x : x + 61], None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
            tile = np.full((88 + len(badge), 500, 3), 255, np.uint8)
            tile[88:, : badge.shape[1]] = badge
            for line, s in enumerate([f"the badge of id {r['instance_id']}, enlarged 5 times", *show[r["instance_id"]].split("; ")]):
                text(tile, s, 0, 20 + 22 * line)
            tiles.append(tile)
    return stack([np.vstack([head, out]), np.hstack(tiles)]) if tiles else np.vstack([head, out])


def report(out_dir, results, exports):
    out = Path(out_dir)
    log = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
    ans = {e["request_id"]: load(results, e) for e in log}  # ponytail: every answer stays in memory, about 0.3 MB each
    masks = lambda e: [s["segmentation"] for s in ans[e["request_id"]][1]]
    sends = {}  # (method, image id, prompt) -> variant -> log entry
    for e in log:
        sends.setdefault((e["method"], e["image_id"], e["prompt"]), {})[e["variant"]] = e
    rep = {"requests": len(log), "request ids, distinct": len(ans), "frames": len({e["image_id"] for e in log}), "broken": [], "export": {}}
    view = {}  # request id -> (id, state of its number, label value under its number) per instance

    for method in METHODS:
        c = rep[method] = Counter()
        for e in log:
            if e["method"] != method:
                continue
            body, stored = ans[e["request_id"]]
            recs, label = body["instances"], decode(body["label_png_b64"])
            numbers = read_numbers(decode(body["annotated_jpg_b64"]), recs)
            spots, rad = segment.badges(recs, (body["image_width"], body["image_height"]))
            seen = view[e["request_id"]] = [(r["instance_id"], state, int(label[y, x])) for r, (_, state), (x, y) in zip(recs, numbers, spots)]
            misread = [[r["instance_id"], n, x, y] for (n, state), r, (x, y) in zip(numbers, recs, spots) if n != r["instance_id"] and state not in UNREADABLE]
            broken = [{"rule": rule, **e} for rule in check(body, stored)] + [{"rule": NUMBER_RULE, "id, number read, x, y": misread, **e}] * bool(misread)
            rep["broken"] += broken
            c["answers"] += 1
            c["answers that keep every rule"] += not broken
            c["request ids well-formed"] += well_formed(e["request_id"])
            c["answers that GET /v1/results returns unchanged with cached true"] += e["replayed"]
            g = GROUPS.get(e["variant"])
            if g:
                edge = lambda x, y: min(x, y, body["image_width"] - 1 - x, body["image_height"] - 1 - y)
                unreadable, elsewhere = sum(state in UNREADABLE for _, state, _ in seen), sum(under not in (0, i) for i, _, under in seen)
                c[f"{g}: answers"] += 1
                c[f"{g}: answers without an instance"] += not recs
                c[f"{g}: answers with 10 or more instances"] += len(recs) >= 10
                c[f"{g}: instances"] += len(recs)
                c[f"{g}: most instances in one answer"] = max(c[f"{g}: most instances in one answer"], len(recs))
                for s in STATES:
                    c[f"{g}: numbers {s}"] += sum(state == s for _, state, _ in seen)
                c[f"{g}: answers with a number of which one digit or nothing shows"] += unreadable > 0
                c[f"{g}: answers with 10 or more instances and such a number"] += unreadable > 0 and len(recs) >= 10
                c[f"{g}: numbers moved off their anchor"] += sum(list(p) != r["anchor_px"] for p, r in zip(spots, recs))
                c[f"{g}: badges that the image border cuts"] += sum(edge(*p) < rad + stroke(rad) - 1 for p in spots)
                c[f"{g}: numbers on a pixel outside every mask"] += sum(under == 0 for _, _, under in seen)
                c[f"{g}: numbers on a pixel that the label image gives to another id"] += elsewhere
                c[f"{g}: answers with a number on such a pixel"] += elsewhere > 0

        frames = {}  # image id -> the first answers to its prompts
        for (m, image_id, _), v in sends.items():
            if m != method:
                continue
            frames.setdefault(image_id, []).append(v["first"])
            (a, sa), (b, sb) = ans[v["first"]["request_id"]], ans[v["second"]["request_id"]]
            differs = diff(sa, sb, list(sa[0]) if sa else [])
            same = not {"count", "instance_id", "score", "bbox_xywh", "area_px", "segmentation"} & set(differs)
            tied = sum(x["score"] == y["score"] for x, y in zip(sa, sa[1:]))
            c["requests sent twice"] += 1
            c["second answer: same ids, scores, boxes, areas and masks"] += same
            c["second answer: same label PNG, byte for byte"] += a["label_png_b64"] == b["label_png_b64"]
            c["second answer: every field of every instance the same"] += not differs
            c["second answer: same annotated JPEG, byte for byte"] += a["annotated_jpg_b64"] == b["annotated_jpg_b64"]
            for key in differs:
                c[f"second answer: {key} differs"] += 1
            c["answers with two equal scores"] += tied > 0
            c["pairs of neighbouring ids with equal scores"] += tied
            c["answers with two equal scores, same order in the second answer"] += tied > 0 and same
            # what an id is not: the same object in a changed frame
            for variant in ("crop", "resize"):
                if variant in v:
                    pairs = same_objects(masks(v["first"]), back(masks(v[variant]), variant, a["image_width"], a["image_height"]))
                    v[variant]["found"], v[variant]["changed"] = len(pairs), sum(i != j for i, j in pairs)
                    c[f"{variant}: objects found in both frames"] += len(pairs)
                    c[f"{variant}: of these, more than one instance in an answer"] += len(pairs) * (max(len(sa), len(masks(v[variant]))) > 1)
                    c[f"{variant}: of these, another id"] += v[variant]["changed"]
                    c[f"{variant}: requests with an object found in both frames"] += len(pairs) > 0
                    c[f"{variant}: of these requests, an object has another id"] += v[variant]["changed"] > 0
                    c[f"{variant}: objects with id 1 found in both frames"] += sum(i == 1 for i, _ in pairs)
                    c[f"{variant}: of these, another id than 1"] += sum(i == 1 and j != 1 for i, j in pairs)
        # what an id is not: the same object under another prompt
        for first in frames.values():
            for x, y in combinations(first, 2):
                pairs = same_objects(masks(x), masks(y))
                c["other prompt: objects found under two prompts"] += len(pairs)
                c["other prompt: of these, more than one instance in an answer"] += len(pairs) * (max(len(masks(x)), len(masks(y))) > 1)
                c["other prompt: of these, another id"] += sum(i != j for i, j in pairs)

    for folder in exports:
        meta = json.loads((Path(folder) / "meta.json").read_text())
        wanted = {(e["image_id"], e["category_id"]): e for e in log if e["method"] == meta["method"] and e["variant"] == "first" and e["image_id"]}
        groups = {key: [] for key in wanted}
        x = rep["export"][Path(folder).name] = {
            "records": 0, "records with a score above the live threshold": 0, "records with a score exactly at the live threshold": 0,
            "image-prompt pairs compared": len(wanted), "live answer equals the export cut": 0, "instances in them": 0, "mismatches": [],
        }  # fmt: skip
        for p in json.loads((Path(folder) / "predictions.json").read_text()):
            x["records"] += 1
            x["records with a score above the live threshold"] += p["score"] > meta["live_score_thr"]
            x["records with a score exactly at the live threshold"] += p["score"] == meta["live_score_thr"]
            if (p["image_id"], p["category_id"]) in groups and p["score"] > meta["live_score_thr"] - 0.01:  # a little more, to explain a mismatch
                groups[p["image_id"], p["category_id"]].append(p)
        for key, e in wanted.items():
            stored = ans[e["request_id"]][1]
            differs = diff(stored, live_cut(groups[key], meta), EXPORT_KEYS)
            x["live answer equals the export cut"] += not differs
            x["instances in them"] += len(stored) * (not differs)
            if differs:
                near = lambda recs: [(r["instance_id"], r["score"], r["area_px"]) for r in recs]
                x["mismatches"].append({**e, "differs": differs, "live id, score, area": near(stored), "export id, score, area": near(groups[key])})

    # examples: two models on the chair frame, the most overlap, equal scores answered twice, a crop that renumbers,
    # numbers that cannot be read or sit on another instance's label, every broken rule
    of = lambda method: [e for e in log if e["method"] == method and e["variant"] == "first" and e["image_id"] and 2 <= len(masks(e)) <= 12]
    shared = lambda e: int((sum(mask_util.decode(m).astype(int) for m in masks(e)) > 1).sum())
    ties = lambda e: sum(a["score"] == b["score"] for a, b in zip(ans[e["request_id"]][1], ans[e["request_id"]][1][1:]))
    where = lambda e: f"Image {e['image_id']} ({Path(e['file']).name})" if e["image_id"] else "The chair example"
    overlap, tied = max(of("sam3"), key=shared), max(of("sam3"), key=lambda e: (ties(e), len(masks(e))))
    crop = max((v for v in sends.values() if "crop" in v and v["first"]["image_id"] and len(masks(v["first"])) <= 12), key=lambda v: v["crop"]["changed"])
    pictures = {
        "1_chair_sam3": [picture(results, sends["sam3", 0, "chair"]["first"], "The chair example, SAM 3. Left: annotated image. Middle: label image, pixel value = id, in the colours of the left image. Right: the instances.")],
        "3_overlap_sam3": [picture(results, overlap, f"{where(overlap)}, SAM 3: of the answers with at most 12 instances, the one with the most overlap between masks ({shared(overlap)} px). The label image shows the smaller mask there.")],
        "4_same_request_twice": [
            picture(results, tied, f"{where(tied)}, SAM 3, first answer. {ties(tied)} pairs of neighbouring ids have exactly equal scores (see the table)."),
            picture(results, sends[tied["method"], tied["image_id"], tied["prompt"]]["second"], "The same request sent again: another request id, the same ids, scores, boxes and label image."),
        ],
        "5_crop_renumbers": [
            picture(results, crop["first"], f"{where(crop['first'])}, the frame as it is."),
            picture(results, crop["crop"], f"The same frame with 5% cut off at the left and top: {crop['crop']['changed']} of the {crop['crop']['found']} objects found in both frames have another id."),
        ],
    }  # fmt: skip
    flaws = lambda e: {i: state + f"; label image under the number: id {under}" * (under not in (0, i)) for i, state, under in view[e["request_id"]] if state in UNREADABLE or under not in (0, i)}
    kinds = {  # file name: what is wrong, and the test for an instance that shows it
        "6_digit_cut_by_the_border": ("ONE OF TWO DIGITS IS CUT OFF BY THE IMAGE BORDER", lambda i, state, under: state == STATES[3]),
        "7_digit_under_a_later_badge": ("ONE OF TWO DIGITS IS UNDER A LATER BADGE", lambda i, state, under: state == STATES[4]),
        "8_number_under_a_later_badge": ("A NUMBER IS HIDDEN", lambda i, state, under: state in STATES[5:]),
        "9_number_on_another_label": ("A READABLE NUMBER SITS ON A PIXEL THAT THE LABEL IMAGE GIVES TO ANOTHER ID", lambda i, state, under: under not in (0, i) and state not in UNREADABLE),
    }
    chosen = []
    for name, (wrong, kind) in kinds.items():  # for each kind the SAM 3 answer with the fewest instances that has it, if possible one not shown yet
        e = min((e for e in log if e["method"] == "sam3" and e["variant"] == "first" and any(kind(*v) for v in view[e["request_id"]])), key=lambda e: (e in chosen, len(masks(e))), default=None)
        if e:
            chosen.append(e)
            pictures[name] = [picture(results, e, f"{wrong}: {where(e)}, SAM 3. Below: the badges that are affected, enlarged; magenta is outside the image.", flaws(e))]
    for b in {b["rule"]: b for b in reversed(rep["broken"])}.values():  # the first answer that breaks each rule
        misread = {i: f"fits the number {n} better than its own" for i, n, _, _ in b.get("id, number read, x, y", [])}
        pictures[f"10_broken_{b['rule'].replace(' ', '_')}"] = [picture(results, b, f"BROKEN RULE: {b['rule']}. {where(b)}, {b['method']}, {b['variant']} request.", misread)]
    (out / "examples").mkdir(exist_ok=True)
    for name, rows in {**pictures, "sheet": sum(pictures.values(), [])}.items():
        cv2.imwrite(str(out / "examples" / f"{name}.jpg"), stack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])

    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print(f"{rep['requests']} requests on {rep['frames']} frames, {rep['request ids, distinct']} distinct request ids, {len(rep['broken'])} broken rules")
    for b in rep["broken"]:
        print(f"  BROKEN: {b['rule']}: {b['method']}, image {b['image_id']}, prompt '{b['prompt']}', {b['variant']}, request {b['request_id']} {b.get('id, number read, x, y', '')}")
    for method in METHODS:
        print(method)
        for name, value in rep[method].items():
            print(f"  {value:6d}  {name}")
    for name, x in rep["export"].items():
        print(f"{name}: {x['records']} records, {x['records with a score above the live threshold']} above the live threshold, {x['records with a score exactly at the live threshold']} exactly at it")
        print(f"  {x['live answer equals the export cut']} of {x['image-prompt pairs compared']} live answers equal the export cut ({x['instances in them']} instances)")
        for m in x["mismatches"]:
            print(f"  MISMATCH image {m['image_id']}, prompt '{m['prompt']}', request {m['request_id']}: {m['differs']}\n    live   {m['live id, score, area']}\n    export {m['export id, score, area']}")


if __name__ == "__main__":
    if sys.argv[1] == "send":
        with httpx.Client(base_url=os.environ.get("SEG_URL", "http://127.0.0.1:8000"), timeout=300) as client:
            send(client, *sys.argv[2:5])
    else:
        report(sys.argv[2], sys.argv[3], sys.argv[4:])
