"""The dominant visible colour: how often the colour name of an instance is right.

    python -m evaluation.colour fetch DATA_DIR
    python -m evaluation.colour paco DATA_DIR OUT_DIR val|test
    python -m evaluation.colour ovad DATA_DIR OUT_DIR
    python -m evaluation.colour server DATA_DIR OUT_DIR SEG_URL sam3 COUNT

fetch downloads the COCO train2017 images that the PACO-LVIS val and test objects need. paco and ovad name the colour
on the ground-truth masks, so mask errors do not leak into the score; they need the colour table but no model.
server sends COUNT PACO val objects through a running segmentation server, with the object's category as the prompt,
and scores the colour of the returned instance. It reads the returned masks from the server's results folder, so it
runs on the server's machine. Every run prints its scores and writes them to OUT_DIR with one row per object, next
to example sheets.
"""

import io
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image
from pycocotools import mask as mask_util

from server import segment as seg

COLORS = seg.COLORS
OVAD_NAMES = {"gray": "grey", "violet": "purple"}  # OVAD's tan has no counterpart among our 11 names
COCO_URL = "http://images.cocodataset.org/"
MATCH_IOU = 0.5
FONT = cv2.FONT_HERSHEY_SIMPLEX
LEGEND = "Faded: outside the mask. Square: median colour of the mask. Green: our name is right (light_ or dark_ in the label is ignored), red: wrong."


def plain(name):
    """An LVIS category name in plain words: "car_(automobile)" becomes "car"."""
    return re.sub(r"_\(.*\)", "", name).replace("_", " ")


def paco_objects(path):
    """PACO-LVIS objects (not parts) with a mask and exactly one dominant colour.

    "label" is PACO's name (29 names: 9 colours also come as light_ and dark_), "labels" holds it without the prefix.
    """
    d = json.loads(Path(path).read_text())
    attribute = {a["id"]: a["name"] for a in d["attributes"]}
    category = {c["id"]: c for c in d["categories"]}
    image = {im["id"]: im for im in d["images"]}
    out = []
    for a in d["annotations"]:
        if category[a["category_id"]]["supercategory"] != "OBJECT" or len(a["dom_color_ids"]) != 1 or not a["segmentation"]:
            continue
        label = attribute[a["dom_color_ids"][0]]
        name = label.removeprefix("light_").removeprefix("dark_")
        if name not in COLORS:  # other(color)
            continue
        im = image[a["image_id"]]
        out.append({
            "id": a["id"], "file_name": im["file_name"], "width": im["width"], "height": im["height"], "segmentation": a["segmentation"],
            "category": plain(category[a["category_id"]]["name"]), "label": label, "labels": [name],
            "transparent": "transparent" in [attribute[i] for i in a["attribute_ids"]],
        })  # fmt: skip
    return out


def ovad_objects(ovad_json, coco_json):
    """OVAD instances marked single-coloured that have a positive colour, joined to the COCO masks by image, category and box.

    "labels" holds every positive colour: each of them counts as right. Crowd regions and boxes OVAD changed do not join.
    """
    d, coco = json.loads(Path(ovad_json).read_text()), json.loads(Path(coco_json).read_text())
    key = lambda a: (a["image_id"], a["category_id"], tuple(round(v, 2) for v in a["bbox"]))
    masks = {key(a): a["segmentation"] for a in coco["annotations"] if not a["iscrowd"]}
    colour = {a["id"]: a["name"].split(":")[1] for a in d["attributes"] if a["type"] == "color"}  # not clothes or hair colour
    single = next(a["id"] for a in d["attributes"] if a["name"] == "color quantity:single-colored/unicolored")
    category = {c["id"]: c["name"] for c in d["categories"]}
    image = {im["id"]: im for im in d["images"]}
    out = []
    for a in d["annotations"]:
        positive = [name for i, name in colour.items() if a["att_vec"][i] == 1]  # 1 positive, 0 negative, -1 unknown
        if a["att_vec"][single] == 1 and positive and key(a) in masks:
            im = image[a["image_id"]]
            out.append({
                "id": a["id"], "file_name": im["file_name"], "width": im["width"], "height": im["height"], "segmentation": masks[key(a)],
                "category": category[a["category_id"]], "label": "+".join(positive), "labels": [OVAD_NAMES.get(p, p) for p in positive],
            })  # fmt: skip
    return out


def fetch(names, folder):
    """Download the COCO images ("train2017/x.jpg") missing in the folder and check that every one opens.

    Returns name -> "present", "downloaded" or "failed".
    """

    def one(name):
        path = Path(folder) / name
        try:
            raw = path.read_bytes() if path.exists() else urllib.request.urlopen(COCO_URL + name, timeout=60).read()
            Image.open(io.BytesIO(raw)).load()  # decoded before it is written: a broken download is never kept
        except Exception:
            return "failed"
        if path.exists():
            return "present"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".part").write_bytes(raw)
        path.with_suffix(".part").rename(path)
        return "downloaded"

    with ThreadPoolExecutor(16) as pool:
        return dict(zip(names, pool.map(one, names)))


@lru_cache(maxsize=4)
def load_rgb(path, width, height):
    """An image as an RGB array. A size other than the one in the annotations would put every mask in the wrong place."""
    image = Image.open(path).convert("RGB")
    assert image.size == (width, height), f"{path} is {image.size}, the annotations say {(width, height)}"
    return np.asarray(image)


def rle_of(o):
    """The mask of an object as COCO RLE, from polygons or RLE."""
    s = o["segmentation"]
    return mask_util.merge(mask_util.frPyObjects(s, o["height"], o["width"])) if isinstance(s, list) else s


def name_on_masks(objects, image_dir):
    """Our colour name on the mask of every object: adds "color", "color_top2", "color_rgb", "bbox_xywh" and "area_px".

    Returns the objects with a mask of at least one pixel, ordered by image.
    """
    out = []
    for o in sorted(objects, key=lambda o: (o["file_name"], o["id"])):
        mask = mask_util.decode(rle_of(o)).astype(bool)
        if mask.any():  # a polygon thinner than a pixel leaves nothing
            d = seg.describe(load_rgb(Path(image_dir) / o["file_name"], o["width"], o["height"]), mask)
            out.append({**o, **{k: d[k] for k in ("color", "color_top2", "color_rgb", "bbox_xywh", "area_px")}})
    return out


def through_server(objects, image_dir, url, method):
    """Ask a running server for every object: the prompt is its category, the answer is the returned instance whose mask
    matches the ground-truth mask best. Sets "returned" to that record, or to None when no instance reaches IoU 0.5,
    and "instances_returned" to the number of instances the server returned for the prompt.

    Returns the config name of the server.
    """
    groups = {}
    for o in objects:
        groups.setdefault((o["category"], o["file_name"]), []).append(o)
    with httpx.Client(base_url=url, timeout=120) as client:
        for (category, file_name), group in sorted(groups.items()):  # by category
            image = (Path(file_name).name, (Path(image_dir) / file_name).read_bytes())
            r = client.post("/v1/segment", files={"image": image}, data={"prompt": category, "method": method})
            r.raise_for_status()
            body = r.json()
            recs = json.loads((seg.DATA / "results" / body["request_id"] / "records.json").read_text())  # the response has no masks
            for o in group:
                iou = mask_util.iou([p["segmentation"] for p in recs], [rle_of(o)], [0])[:, 0] if recs else np.zeros(0)
                best = int(iou.argmax()) if len(iou) and iou.max() >= MATCH_IOU else None
                o["returned"] = None if best is None else {**recs[best], "iou": round(float(iou[best]), 4), "request_id": body["request_id"]}
                o["instances_returned"] = len(recs)
    return body["config"]


def interval(stat, n):
    """95% percentile bootstrap interval of stat(indices), drawing the n objects again with replacement."""
    rng = np.random.default_rng(0)
    return [round(float(v), 4) for v in np.percentile([stat(rng.integers(0, n, n)) for _ in range(2000)], [2.5, 97.5])]


def named(rows, names):
    """The share of the rows that we named each of `names`, and "other" for the rest."""
    n = Counter(r["color"] for r in rows)
    counts = {**{k: n[k] for k in names}, "other": len(rows) - sum(n[k] for k in names)}
    return {k: round(v / max(len(rows), 1), 4) for k, v in counts.items()}


def score(rows):
    """Accuracy of "color" and "color_top2" against "labels", the names that count as right, over the rows."""
    pred = np.array([COLORS.index(r["color"]) for r in rows])
    top1 = np.array([r["color"] in r["labels"] for r in rows])
    top2 = top1 | np.array([r["color_top2"] in r["labels"] for r in rows])
    # the confusion matrix and the recall per name need one label per object: tan and objects with two right names stay out
    label = np.array([COLORS.index(r["labels"][0]) if len(r["labels"]) == 1 and r["labels"][0] in COLORS else -1 for r in rows])
    confusion = np.zeros((len(COLORS), len(COLORS)), int)
    np.add.at(confusion, (label[label >= 0], pred[label >= 0]), 1)
    macro = lambda i: float(np.mean([(pred[i][label[i] == k] == k).mean() for k in np.unique(label[i][label[i] >= 0])]))
    majority, count = Counter(name for r in rows for name in set(r["labels"])).most_common(1)[0]
    n = len(rows)
    white = [r for r in rows if r["labels"] == ["white"]]
    return {
        "objects": n,
        "top1": round(float(top1.mean()), 4), "top1_ci95": interval(lambda i: top1[i].mean(), n),
        "top2": round(float(top2.mean()), 4), "top2_ci95": interval(lambda i: top2[i].mean(), n),
        "macro_recall": round(macro(np.arange(n)), 4), "macro_recall_ci95": interval(macro, n), "names_with_objects": int((confusion.sum(1) > 0).sum()),
        "majority_name": majority, "majority_accuracy": round(count / n, 4),
        "white_objects": len(white), "white_named": named(white, ["white", "grey", "brown"]),
        "confusion": confusion.tolist(),
    }  # fmt: skip


def shares(d):
    return ", ".join(f"{k} {v:.3f}" for k, v in d.items())


def report(title, rows):
    """Print the scores of the rows under a title and return them."""
    s = score(rows)
    print(f"\n{title}: {s['objects']} objects")
    print(f"  top-1 {s['top1']:.3f} {s['top1_ci95']}, top-2 {s['top2']:.3f} {s['top2_ci95']}", end="")
    print(f", macro recall {s['macro_recall']:.3f} {s['macro_recall_ci95']} over {s['names_with_objects']} names")
    print(f"  always answering '{s['majority_name']}' would score {s['majority_accuracy']:.3f}")
    print(f"  the {s['white_objects']} objects labelled white are named: {shares(s['white_named'])}")
    print("  confusion, rows: label, columns: our name\n  " + " " * 7 + "".join(f"{c:>7}" for c in COLORS))
    for c, line in zip(COLORS, s["confusion"]):
        print(f"  {c:<7}" + "".join(f"{v:>7}" for v in line))
    return s


def sheet(rows, image_dir, path, title, columns=5, tile=300):
    """A JPEG sheet of object crops with the mask outlined and the rest faded. Under each: category, label, our name and the median colour of the mask."""
    canvas = np.full((60 + -(-len(rows) // columns) * (tile + 70), columns * tile, 3), 255, np.uint8)
    for k, text in enumerate((title, LEGEND)):
        cv2.putText(canvas, text, (8, 22 + 22 * k), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for i, o in enumerate(rows):
        rgb, mask = load_rgb(Path(image_dir) / o["file_name"], o["width"], o["height"]), np.ascontiguousarray(mask_util.decode(rle_of(o)))
        x, y, w, h = o["bbox_xywh"]
        pad = max(max(w, h) // 4, 12)
        x0, y0, x1, y1 = max(x - pad, 0), max(y - pad, 0), x + w + pad, y + h + pad
        crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
        f = (tile - 10) / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC)
        small = cv2.resize(mask[y0:y1, x0:x1], crop.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        crop[small == 0] = crop[small == 0] // 4 + 191  # the outline alone would hide the holes of a mask
        outline = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(crop, outline, -1, (0, 0, 0), 3)
        cv2.drawContours(crop, outline, -1, (0, 255, 255), 1)
        ox, oy = (i % columns) * tile + 5, 60 + (i // columns) * (tile + 70)
        canvas[oy : oy + crop.shape[0], ox : ox + crop.shape[1]] = crop
        ours = (f"ours: {o['color']}, 2nd {o['color_top2']}", (0, 130, 0) if o["color"] in o["labels"] else (0, 0, 220))
        for k, (text, colour) in enumerate([(o["category"], (0, 0, 0)), (f"label: {o['label']}", (0, 0, 0)), ours]):
            cv2.putText(canvas, text, (ox, oy + tile + 8 + 20 * k), FONT, 0.5, colour, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (ox + tile - 50, oy + tile - 5), (ox + tile - 15, oy + tile + 30), o["color_rgb"][::-1], -1)
        cv2.rectangle(canvas, (ox + tile - 50, oy + tile - 5), (ox + tile - 15, oy + tile + 30), (0, 0, 0), 1)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def sheets(rows, count, image_dir, stem, title):
    """Sheets of 20 crops each from a random sample of the rows, always the same sample."""
    sample = random.Random(0).sample(rows, min(count, len(rows)))
    for i in range(0, len(sample), 20):
        sheet(sample[i : i + 20], image_dir, f"{stem}_{i // 20 + 1}.jpg", title)


def save(path, scores, rows):
    path.write_text(json.dumps({"scores": scores, "rows": [{k: v for k, v in r.items() if k != "segmentation"} for r in rows]}))


if __name__ == "__main__":
    command, data = sys.argv[1], Path(sys.argv[2])
    paco = lambda split: paco_objects(data / f"paco/paco_lvis_v1_{split}.json")
    if command == "fetch":
        got = fetch(sorted({o["file_name"] for split in ("val", "test") for o in paco(split) if o["file_name"].startswith("train2017/")}), data / "coco")
        print(f"{len(got)} train2017 images needed: {dict(Counter(got.values()))}", *[n for n, status in got.items() if status == "failed"])
        sys.exit()
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    seg.load_colours()
    wrong = lambda rows: [r for r in rows if r["color"] not in r["labels"]]
    strict = lambda rows: [r for r in rows if r["label"] in COLORS]  # PACO labels without light_ or dark_

    if command == "paco":
        split = sys.argv[4]
        objects = paco(split)
        rows = name_on_masks(objects, data / "coco")
        opaque = [r for r in rows if not r["transparent"]]  # objects labelled translucent stay in
        title = f"PACO-LVIS {split}, ground-truth masks"
        print(f"{title}: {len(objects)} objects with one dominant colour, {len(rows)} with a mask, {len(rows) - len(opaque)} of them labelled transparent")
        scores = {
            "strict": report(f"{title}, strict (labels without light_ or dark_ only)", strict(opaque)),
            "collapsed": report(f"{title}, collapsed (light_ and dark_ stripped)", opaque),
            "transparent": report(f"{title}, objects labelled transparent, collapsed", [r for r in rows if r["transparent"]]),
        }
        print("\nhow each PACO label is named (objects not labelled transparent):")
        for label, n in Counter(r["label"] for r in opaque).most_common():
            group = [r for r in opaque if r["label"] == label]
            print(f"  {label} ({n}): {shares(named(group, [c for c, _ in Counter(r['color'] for r in group).most_common(3)]))}")
        save(out / f"paco_{split}.json", scores, rows)
        sheets(opaque, 40, data / "coco", out / f"paco_{split}_random", f"{title}: random objects")
        sheets(wrong(opaque), 20, data / "coco", out / f"paco_{split}_wrong", f"{title}: random wrong answers")
        sheets([r for r in opaque if r["label"] == "white"], 40, data / "coco", out / f"paco_{split}_white", f"{title}: random objects labelled white")
        chromatic = [r for r in strict(opaque) if r["label"] not in ("black", "grey", "white", "brown")]
        sheets(chromatic, 40, data / "coco", out / f"paco_{split}_chromatic", f"{title}: random objects with a chromatic label")

    elif command == "ovad":
        objects = ovad_objects(data / "ovad/ovad2000.json", data / "coco/annotations/instances_val2017.json")
        rows = name_on_masks(objects, data / "coco/val2017")
        tan = [r for r in rows if "tan" in r["labels"]]
        title = "OVAD on COCO val2017 masks, single-coloured instances"
        print(f"{title}: {len(objects)} joined to a COCO mask, {len(rows)} with a mask of at least one pixel")
        scores = {
            "with_tan": report(f"{title}, with tan (we have no such name, so tan alone is always wrong)", rows),
            "without_tan": report(f"{title}, without the instances that have tan as a positive colour", [r for r in rows if "tan" not in r["labels"]]),
        }
        tan_named = named(tan, ["brown", "white", "grey", "orange", "yellow", "pink"])
        print(f"\nthe {len(tan)} instances with tan as a positive colour are named: {shares(tan_named)}")
        save(out / "ovad.json", scores, rows)
        sheets(rows, 20, data / "coco/val2017", out / "ovad_random", f"{title}: random objects")
        sheets(wrong(rows), 20, data / "coco/val2017", out / "ovad_wrong", f"{title}: random wrong answers")
        sheets([r for r in rows if r["labels"] == ["white"]], 20, data / "coco/val2017", out / "ovad_white", f"{title}: random objects labelled white")

    elif command == "server":
        url, method, count = sys.argv[4], sys.argv[5], int(sys.argv[6])
        rows = name_on_masks(random.Random(0).sample([o for o in paco("val") if not o["transparent"]], count), data / "coco")
        config = through_server(rows, data / "coco", url, method)
        found = [r for r in rows if r["returned"]]
        end = [{**r, **r["returned"]} for r in found]  # the colour, box and mask of the returned instance replace those of the ground truth
        missed = [r for r in rows if not r["returned"]]
        nothing = sum(not r["instances_returned"] for r in missed)
        hit = np.array([bool(r["returned"]) for r in rows])
        good = np.array([bool(r["returned"]) and r["returned"]["color"] in r["labels"] for r in rows])
        title = f"PACO-LVIS val through the server, {config}"
        print(f"{title}: {len(rows)} objects, {len(found)} found (a returned instance with mask IoU of at least {MATCH_IOU})")
        scores = {
            "config": config, "objects": len(rows),
            "found": round(float(hit.mean()), 4), "found_ci95": interval(lambda i: hit[i].mean(), len(rows)),
            "not_found_nothing_returned": nothing, "not_found_returned_below_iou": len(missed) - nothing,
            "found_and_right": round(float(good.mean()), 4), "found_and_right_ci95": interval(lambda i: good[i].mean(), len(rows)),
            "same_name_on_both_masks": round(float(np.mean([e["color"] == r["color"] for e, r in zip(end, found)])), 4),
            "mean_iou_of_found": round(float(np.mean([e["iou"] for e in end])), 4),
            "returned_strict": report(f"{title}, colour of the returned instance, found objects, strict", strict(end)),
            "returned_collapsed": report(f"{title}, colour of the returned instance, found objects, collapsed", end),
            "ground_truth_mask_strict": report(f"{title}, the same found objects named on their ground-truth masks, strict", strict(found)),
            "ground_truth_mask_collapsed": report(f"{title}, the same found objects named on their ground-truth masks, collapsed", found),
        }  # fmt: skip
        print(f"\nfound {scores['found']:.3f} {scores['found_ci95']}", end="")
        print(f", found and named right (collapsed) {scores['found_and_right']:.3f} {scores['found_and_right_ci95']} of all {len(rows)} objects")
        print(f"the returned mask gets the same name as the ground-truth mask for {scores['same_name_on_both_masks']:.3f} of the found objects", end="")
        print(f", mean IoU {scores['mean_iou_of_found']:.3f}")
        print(f"not found: {len(missed)}. For {nothing} of them the server returned no instance, for {len(missed) - nothing} only instances with mask IoU under {MATCH_IOU}")
        slim = lambda record: record and {k: v for k, v in record.items() if k != "segmentation"}
        save(out / f"server_{method}.json", scores, [{**r, "returned": slim(r["returned"])} for r in rows])
        sheets(end, 40, data / "coco", out / f"server_{method}_random", f"{title}: random found objects, returned mask")
        sheets(wrong(end), 20, data / "coco", out / f"server_{method}_wrong", f"{title}: random wrong answers, returned mask")
        sheets(missed, 20, data / "coco", out / f"server_{method}_notfound", f"{title}: no returned instance with mask IoU of at least {MATCH_IOU}; ground-truth mask, name on it")
