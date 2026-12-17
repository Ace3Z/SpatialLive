"""The mask: score exported masks against COCO-format ground truth, and check that the export keeps its rules.

    python -m evaluation.masks GT_JSON OUT_DIR PREDICTIONS_FOLDER [PREDICTIONS_FOLDER ...]

Writes OUT_DIR/masks_<predictions folder>.json for every folder and prints a table. Give several folders in
one call to also compare their masks on the objects that both found, and the objects each finds with as many masks as
the other returns.
"""

import contextlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util
from pycocotools.cocoeval import COCOeval

from evaluation.common import load_ground_truth, load_predictions


def _evaluate(gt, preds, image_ids):
    """pycocotools' matching of the predictions to the ground truth of these images."""
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes([dict(p) for p in preds]), "segm")  # loadRes adds keys to the records it gets
        ev.params.imgIds = sorted(image_ids)
        ev.evaluate()
    return ev


def average_precision(gt, preds, image_ids=None):
    """COCO mask AP on the given images (default: all), overall and per category name.

    AR100 is the share of labelled objects found by any of the up to 100 masks per image and category, averaged like AP.
    """
    image_ids = set(gt.getImgIds() if image_ids is None else image_ids)
    preds = [p for p in preds if p["image_id"] in image_ids]
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    instances = Counter(a["category_id"] for a in gt.dataset["annotations"] if a["image_id"] in image_ids and not a["iscrowd"])
    if not preds:  # loadRes cannot take an empty list
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AR100": 0.0, "per_category": {names[c]: {"AP": 0.0, "instances": n} for c, n in sorted(instances.items())}}
    ev = _evaluate(gt, preds, image_ids)
    with contextlib.redirect_stdout(io.StringIO()):
        ev.accumulate()
        ev.summarize()
    per = {}
    for k, c in enumerate(ev.params.catIds):
        p = ev.eval["precision"][:, :, k, 0, -1]  # every IoU and recall level, this category, all sizes, 100 detections
        if (p > -1).any():  # -1 marks a category without ground truth
            per[names[c]] = {"AP": round(float(p.mean()), 4), "instances": instances[c]}
    ap, ap50, ap75, ar100 = (round(float(ev.stats[i]), 4) for i in (0, 1, 2, 8))
    return {"AP": ap, "AP50": ap50, "AP75": ap75, "AR100": ar100, "per_category": per}


def present_only(gt, preds):
    """The predictions for categories that the ground truth has in that image: the user only asks for things that are there."""
    present = {(a["image_id"], a["category_id"]) for a in gt.dataset["annotations"]}
    return [p for p in preds if (p["image_id"], p["category_id"]) in present]


def found(gt, preds, score_thr, image_ids=None):
    """What the predictions above score_thr hit, by pycocotools' matching at mask IoU 0.5.

    Returns ({ground truth annotation id: IoU with the mask that found it}, counts). A prediction that found nothing
    counts as on_unlabelled when less than half of its pixels lie on labelled objects of any category. It can then
    not be a labelled object under another name: it is a real object without a label, or a mistake. It counts under
    iou_0.25_to_0.5 when that is its best IoU with a labelled object of the prompted category: a poor mask on the
    right object, which the mask quality of the found objects does not show.
    """
    image_ids = set(gt.getImgIds() if image_ids is None else image_ids)
    live = [p for p in preds if p["score"] > score_thr and p["image_id"] in image_ids]
    labelled = sum(1 for a in gt.dataset["annotations"] if a["image_id"] in image_ids and not a["iscrowd"])
    ious = {}
    counts = {"score_thr": score_thr, "predictions": len(live), "labelled": labelled, "in_crowd": 0, "not_found": 0, "not_found_on_unlabelled": 0, "not_found_iou_0.25_to_0.5": 0}
    if not live:
        return ious, counts
    ev = _evaluate(gt, live, image_ids)
    union = {}  # image id -> every labelled pixel
    for e in ev.evalImgs:
        if e is None or e["aRng"] != ev.params.areaRng[0]:  # keep the entry for objects of every size
            continue
        image_id, key = e["image_id"], (e["image_id"], e["category_id"])
        column = {g["id"]: j for j, g in enumerate(ev._gts[key])}
        objects = [j for j, g in enumerate(ev._gts[key]) if not g["iscrowd"]]
        for row, (dt_id, gt_id, ignored) in enumerate(zip(e["dtIds"], e["dtMatches"][0], e["dtIgnore"][0])):  # [0]: IoU 0.5
            if ignored:  # matched to a crowd region: neither right nor wrong, as in COCO
                counts["in_crowd"] += 1
            elif gt_id:
                ious[int(gt_id)] = float(ev.ious[key][row, column[int(gt_id)]])
            else:
                counts["not_found"] += 1
                if image_id not in union:
                    anns = gt.imgToAnns[image_id]
                    union[image_id] = mask_util.merge([gt.annToRLE(a) for a in anns]) if anns else None
                rle = ev.cocoDt.anns[dt_id]["segmentation"]
                on_labelled = mask_util.area(mask_util.merge([rle, union[image_id]], intersect=True)) if union[image_id] else 0
                counts["not_found_on_unlabelled"] += int(on_labelled < 0.5 * mask_util.area(rle))
                counts["not_found_iou_0.25_to_0.5"] += int(bool(objects) and 0.25 <= ev.ious[key][row, objects].max() < 0.5)
    return ious, counts


def found_with(gt, preds, n, image_ids=None):
    """The labelled objects found by the n most confident predictions (fewer where scores tie).

    Two models with different live thresholds return different numbers of masks; this compares them at the same number.
    """
    image_ids = set(gt.getImgIds() if image_ids is None else image_ids)
    scores = sorted((p["score"] for p in preds if p["image_id"] in image_ids), reverse=True)
    score_thr = scores[n] if n < len(scores) else 0.0
    ious, counts = found(gt, preds, score_thr, image_ids)
    return {"score_thr": score_thr, "predictions": counts["predictions"], "found": len(ious)}


def mask_quality(ious):
    """How close the masks of found objects are to the ground truth masks. Found means IoU 0.5 or more, so no value is below that."""
    ious = list(ious)
    v = np.array(ious or [0.0])  # nothing found: all zeros
    return {
        "objects": len(ious), "iou_mean": round(float(v.mean()), 4), "iou_median": round(float(np.median(v)), 4),
        "iou_above_0.75": round(float((v > 0.75).mean()), 4), "iou_above_0.9": round(float((v > 0.9).mean()), 4),
    }  # fmt: skip


def controls(gt):
    """AP of three sets of predictions made from the ground truth itself: a correct scorer gives 1, about 0 and about 0.

    Not exactly 0: a shifted category can lie on an object of the next category, and in a square image a transposed
    mask keeps its size and can still lie on its object.
    """
    ids = sorted(gt.getCatIds())
    shifted = dict(zip(ids, ids[1:] + ids[:1]))
    same = [{"image_id": a["image_id"], "category_id": a["category_id"], "score": 1.0, "segmentation": gt.annToRLE(a)} for a in gt.dataset["annotations"] if not a["iscrowd"]]
    swap = lambda rle: mask_util.encode(np.asfortranarray(mask_util.decode(rle).T))
    return {
        "ground_truth_against_itself": average_precision(gt, same)["AP"],
        "category_ids_shifted_by_one": average_precision(gt, [{**p, "category_id": shifted[p["category_id"]]} for p in same])["AP"],
        "height_and_width_swapped": average_precision(gt, [{**p, "segmentation": swap(p["segmentation"])} for p in same])["AP"],
    }


def validity(preds, gt, meta):
    """How often the export breaks one of its own rules (server/export.py). Every count is 0 for a correct export."""
    size = {im["id"]: (im["height"], im["width"]) for im in gt.dataset["images"]}
    groups = {}
    for p in preds:
        groups.setdefault((p["image_id"], p["category_id"]), []).append(p)
    bad = dict.fromkeys(("rle_is_not_a_mask_of_the_image_size", "empty_mask", "area_px", "bbox_xywh", "score_not_above_export_threshold", "not_numbered_by_score", "more_than_max_per_prompt", "duplicate_pairs"), 0)
    for (image_id, _), group in groups.items():
        for p in group:
            m = mask_util.decode(p["segmentation"])
            again = mask_util.encode(np.asfortranarray(m))["counts"].decode()  # a cut-off RLE still decodes, to something else
            bad["rle_is_not_a_mask_of_the_image_size"] += m.shape != size[image_id] or again != p["segmentation"]["counts"]
            xs, ys = np.flatnonzero(m.any(0)), np.flatnonzero(m.any(1))
            bad["empty_mask"] += len(xs) == 0
            bad["area_px"] += int(m.sum()) != p["area_px"]
            bad["bbox_xywh"] += len(xs) == 0 or [int(xs[0]), int(ys[0]), int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1)] != p["bbox_xywh"]
            bad["score_not_above_export_threshold"] += p["score"] <= meta["score_thr"]  # kept if above it, with the score as stored (4 decimals)
        scores = [p["score"] for p in group]
        bad["not_numbered_by_score"] += [p["instance_id"] for p in group] != list(range(1, len(group) + 1)) or scores != sorted(scores, reverse=True)
        bad["more_than_max_per_prompt"] += len(group) > meta["max_per_prompt"]
        rles = [p["segmentation"] for p in group]
        bad["duplicate_pairs"] += int((np.triu(mask_util.iou(rles, rles, [0] * len(rles)), 1) > meta["dedup_mask_iou"]).sum())
    return bad


if __name__ == "__main__":
    gt, out, folders = load_ground_truth(sys.argv[1]), Path(sys.argv[2]), [Path(f) for f in sys.argv[3:]]
    out.mkdir(parents=True, exist_ok=True)
    images = gt.dataset["images"]
    groups = {"all": [im["id"] for im in images]}
    if "in_visual_genome" in images[0]:  # SAM 3 lists Visual Genome in its training data
        groups["in Visual Genome"] = [im["id"] for im in images if im["in_visual_genome"]]
        groups["not in Visual Genome"] = [im["id"] for im in images if not im["in_visual_genome"]]
    checks = controls(gt)
    print(f"{sys.argv[1]}: {len(images)} images. Scorer controls, mask AP of " + ", ".join(f"{k.replace('_', ' ')} {v:.3f}" for k, v in checks.items()))

    results, matches, exports = {}, {}, {}
    for folder in folders:
        preds, meta = load_predictions(folder, gt)
        exports[folder] = preds
        results[folder] = {
            "config": meta["config"], "subset": meta["subset"], "ground_truth": Path(sys.argv[1]).name, "records": len(preds),
            "scorer_controls": checks, "validity": validity(preds, gt, meta), "groups": {},
        }  # fmt: skip
        present = present_only(gt, preds)
        for name, ids in groups.items():
            matches[folder, name], counts = found(gt, preds, meta["live_score_thr"], ids)
            results[folder]["groups"][name] = {
                "images": len(ids),
                "every_category_prompted": average_precision(gt, preds, ids),
                "only_present_categories": average_precision(gt, present, ids),
                "above_live_threshold": {**counts, "found": mask_quality(matches[folder, name].values())},
            }

    label = lambda res, name, g: f"{res['config']:<16}{name + ' (' + str(g['images']) + ')':<28}|"
    print(f"\n{'':<44}| every category prompted | only present categories | above the live score threshold (found: a mask reaches IoU 0.5; the IoU columns are of those masks)")
    print(f"{'config':<16}{'images':<28}|   AP    AP50    AP75   |   AP    AP50    AP75    | found of labelled  IoU mean  median  >0.75   >0.9   masks at IoU 0.25 to 0.5")
    for folder, res in results.items():
        for name, g in res["groups"].items():
            a, b, live = g["every_category_prompted"], g["only_present_categories"], g["above_live_threshold"]
            if len(folders) > 1:  # the same objects for every model, so the masks themselves are compared
                both = set.intersection(*(set(matches[f, name]) for f in folders))
                live["found_by_every_folder"] = mask_quality(matches[folder, name][i] for i in both)
                live["with_as_many_masks_as"] = {
                    results[f]["config"]: found_with(gt, exports[folder], results[f]["groups"][name]["above_live_threshold"]["predictions"], groups[name])
                    for f in folders if f != folder
                }  # fmt: skip
            q = live["found"]
            print(
                f"{label(res, name, g)}  {a['AP']:.3f}  {a['AP50']:.3f}  {a['AP75']:.3f}   |  {b['AP']:.3f}  {b['AP50']:.3f}  {b['AP75']:.3f}    |"
                f" {q['objects']:>5} of {live['labelled']:<5}     {q['iou_mean']:.3f}    {q['iou_median']:.3f}   {q['iou_above_0.75']:.3f}   {q['iou_above_0.9']:.3f}"
                f"   {live['not_found_iou_0.25_to_0.5']:>5}"
            )
        (out / f"masks_{folder.name}.json").write_text(json.dumps(res, indent=1))
    if len(folders) > 1:
        print("\nThe live thresholds differ, so above them the models return different numbers of masks. Objects found with as many masks as another model returns:")
        print(f"{'config':<16}{'images':<28}| as many masks as   masks  score above  found of labelled")
        for res in results.values():
            for name, g in res["groups"].items():
                for config, w in g["above_live_threshold"]["with_as_many_masks_as"].items():
                    print(f"{label(res, name, g)} {config:<16} {w['predictions']:>7}  {w['score_thr']:<11}  {w['found']:>5} of {g['above_live_threshold']['labelled']}")
    for folder, res in results.items():
        broken = {k: v for k, v in res["validity"].items() if v}
        print(f"{res['config']}: {res['records']} records, " + (f"BROKEN RULES {broken}" if broken else "every export rule holds"))
