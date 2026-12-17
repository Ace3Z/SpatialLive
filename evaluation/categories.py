"""The prompted category: is an instance returned for a prompt really an object of that category?

    python -m evaluation.categories GT_JSON PREDICTIONS_FOLDER [PREDICTIONS_FOLDER ...]
    python -m evaluation.categories wording GT_JSON IMAGE_DIR SERVER_URL RESULTS_DIR FRAMES
    python -m evaluation.categories sweep GT_JSON PREDICTIONS_FOLDER [PREDICTIONS_FOLDER ...]

The first form scores exports (server/export.py) as a user of the live server would see them, and ends with the
difference between the first export and each other one. The second sends FRAMES images, evenly spread over GT_JSON,
to a running server (server/app.py): every category labelled in a frame, worded six ways. RESULTS_DIR is the folder
in which that server stores the masks of every request. The third scores each export at every score threshold from
0.05 to 0.95: on the development set to choose the live threshold, on another set to check the choice.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_util

from evaluation.common import load_ground_truth, load_predictions
from server.app import clean

MATCH_IOU = 0.5  # a mask finds an object from this overlap on: the loosest level of COCO
NEAR_IOU = 0.1  # below a match, but on the object
WRONG = ("duplicate", "wrong_category", "poor_mask", "unlabelled")
METHODS = ("sam3",)
THRESHOLDS = [i / 20 for i in range(1, 20)]  # 0.05 to 0.95
PLURAL = {"bookshelf": "bookshelves"}  # ponytail: the one irregular plural of the SUN RGB-D names; add those of a new label set
WORDINGS = {
    "repeated": str,  # the same prompt again: how much two answers differ without any change
    "padded": lambda name: f" {name.capitalize()} ",
    "upper": str.upper,
    "plural": lambda name: PLURAL.get(name, name + "s"),
    "article": lambda name: ("an " if name[0] in "aeiou" else "a ") + name,
}


def live(preds, score_thr, max_instances):
    """The records a user of the live server gets: above its threshold, at most its number of instances per prompt.

    The server applies its threshold to the score rounded to 4 decimals, the score that the export holds, so this
    cut is the live answer exactly.
    """
    return [p for p in preds if p["score"] > score_thr and p["instance_id"] <= max_instances]


def ratio(a, b):
    return a / b if b else 0.0


def judge(gt, preds):
    """The verdict on every record by the COCO matching rule at mask IoU 0.5, and the objects that nothing found.

    Returns (verdicts, missed). A verdict is (record, kind, object, IoU with that object); the first kind that applies:
    found           the best still free object of the prompted category with IoU >= 0.5
    crowd           IoU >= 0.5 with a crowd region of the prompted category: neither right nor wrong, as in COCO
    duplicate       IoU >= 0.5 with an object of the prompted category that a higher score already found
    wrong_category  IoU >= 0.5 with an object labelled as another category
    poor_mask       IoU >= 0.1 with an object of the prompted category: the right kind of thing, the wrong outline
    unlabelled      none of these; it may still be a real object where the labels are not exhaustive. Its object is
                    the object of another category that it covers with IoU >= 0.1, if there is one
    With a crowd region the IoU is the share of the returned mask inside the region; a poor mask can be on one.
    """
    by_image = {}
    for p in preds:
        by_image.setdefault(p["image_id"], []).append(p)
    verdicts, missed = [], []
    for image_id in gt.getImgIds():
        anns = gt.loadAnns(gt.getAnnIds(imgIds=image_id))
        dets = sorted(by_image.get(image_id, []), key=lambda p: -p["score"])
        iou = mask_util.iou([p["segmentation"] for p in dets], [gt.annToRLE(a) for a in anns], [a["iscrowd"] for a in anns]) if dets and anns else None
        used = set()
        for i, p in enumerate(dets):
            over = lambda thr, same: [j for j, a in enumerate(anns) if (a["category_id"] == p["category_id"]) == same and iou[i, j] >= thr]
            hit = over(MATCH_IOU, True)
            ordered = (
                ("found", [j for j in hit if j not in used and not anns[j]["iscrowd"]]),
                ("crowd", [j for j in hit if anns[j]["iscrowd"]]),
                ("duplicate", hit),
                ("wrong_category", [j for j in over(MATCH_IOU, False) if not anns[j]["iscrowd"]]),
                ("poor_mask", over(NEAR_IOU, True)),
                ("unlabelled", [j for j in over(NEAR_IOU, False) if not anns[j]["iscrowd"]]),
            )
            # the object with the highest IoU; of equal ones the last, as COCOeval does
            kind, j = next(((kind, max(reversed(js), key=lambda j: iou[i, j])) for kind, js in ordered if js), ("unlabelled", None))
            if kind == "found":
                used.add(j)
            verdicts.append((p, kind, None if j is None else anns[j], 0.0 if j is None else float(iou[i, j])))
        missed += [a for j, a in enumerate(anns) if j not in used and not a["iscrowd"]]
    return verdicts, missed


def operating_point(gt, preds, score_thr, max_instances):
    """What a user gets above the live threshold: found, missed and the kind of each wrong answer, in total and per category."""
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    verdicts, missed = judge(gt, live(preds, score_thr, max_instances))
    per = {n: {"found": 0, "missed": 0, "wrong": 0} for n in names.values()}
    kinds, confusion = Counter(k for _, k, _, _ in verdicts), Counter()
    for p, kind, obj, _ in verdicts:
        if kind != "crowd":
            per[names[p["category_id"]]]["found" if kind == "found" else "wrong"] += 1
        if kind == "wrong_category":
            confusion[names[p["category_id"]], names[obj["category_id"]]] += 1
    for a in missed:
        per[names[a["category_id"]]]["missed"] += 1
    for c in per.values():
        c["precision"], c["recall"] = ratio(c["found"], c["found"] + c["wrong"]), ratio(c["found"], c["found"] + c["missed"])
    found, wrong = kinds["found"], sum(kinds[k] for k in WRONG)
    near_other = sum(kind == "unlabelled" and obj is not None for _, kind, obj, _ in verdicts)
    return {
        "score_thr": score_thr, "max_instances": max_instances, "returned": len(verdicts), "found": found, "missed": len(missed),
        "wrong": {k: kinds[k] for k in WRONG}, "in_crowd": kinds["crowd"],
        "poor_mask_on_crowd": sum(kind == "poor_mask" and obj["iscrowd"] for _, kind, obj, _ in verdicts), "unlabelled_near_other": near_other,
        "precision": ratio(found, found + wrong), "recall": ratio(found, found + len(missed)), "f1": ratio(2 * found, 2 * found + wrong + len(missed)),
        # the share that lies on a labelled object of the prompted category, however good the outline
        "on_category": ratio(found + kinds["duplicate"] + kinds["poor_mask"], found + wrong),
        # the share on an object labelled as another category: from IoU 0.5 (wrong category), and from IoU 0.1 as for a poor mask
        "on_other_category": ratio(kinds["wrong_category"], found + wrong), "near_other_category": ratio(kinds["wrong_category"] + near_other, found + wrong),
        "mean_iou_of_found": ratio(sum(iou for _, k, _, iou in verdicts if k == "found"), found),
        "confusion": [{"prompt": a, "object_is": b, "count": n} for (a, b), n in confusion.most_common()],
        "per_category": {n: c for n, c in per.items() if c["found"] or c["missed"] or c["wrong"]},
    }  # fmt: skip


def prompt_table(gt, preds, score_thr, max_instances):
    """Every (image, category) pair is one prompt: is the category labelled in the image, and did the prompt return anything?

    An instance returned for a category that is not labelled in the image is either on an object labelled as another
    category (the labels contradict it) or on nothing labelled at IoU 0.5 (the labels cannot tell).
    """
    names = {c["id"]: c["name"] for c in gt.dataset["categories"]}
    present = {(a["image_id"], a["category_id"]) for a in gt.dataset["annotations"]}
    answered = {}  # prompt -> the kind of each of its instances
    for p, kind, _, _ in judge(gt, live(preds, score_thr, max_instances))[0]:
        answered.setdefault((p["image_id"], p["category_id"]), []).append(kind)
    pairs = [(i, c) for i in gt.getImgIds() for c in names]
    n = Counter((pair in present, pair in answered) for pair in pairs)
    alarms = [pair for pair in pairs if pair in answered and pair not in present]
    absent = Counter(names[c] for i, c in pairs if (i, c) not in present)
    alarms_of = Counter(names[c] for _, c in alarms)
    images = len(gt.getImgIds())
    return {
        "present_answered": n[True, True], "present_silent": n[True, False], "absent_answered": n[False, True], "absent_silent": n[False, False],
        "false_alarm_rate": ratio(n[False, True], n[False, True] + n[False, False]),  # per prompt for a category that is not labelled in the image
        "silent_rate": ratio(n[True, False], n[True, True] + n[True, False]),  # per prompt for a category that is labelled in the image
        "nothing_found_is_right": ratio(n[False, False], n[True, False] + n[False, False]),
        "images_with_false_alarm": ratio(len({i for i, _ in alarms}), images), "false_alarms_per_image": ratio(len(alarms), images),
        "false_alarm_instances": sum(len(answered[pair]) for pair in alarms),
        "false_alarm_instances_on_other_category": sum(answered[pair].count("wrong_category") for pair in alarms),
        "false_alarms_partly_on_other_category": sum("wrong_category" in answered[pair] for pair in alarms),
        "false_alarms_only_on_other_category": sum(set(answered[pair]) == {"wrong_category"} for pair in alarms),
        "per_category": {name: {"absent": absent[name], "answered": alarms_of[name], "rate": ratio(alarms_of[name], absent[name])} for name in names.values()},
    }  # fmt: skip


def per_image(gt, preds, score_thr, max_instances):
    """One row per image, in the order of the ground truth: found, wrong, missed, and for the false alarm rate the
    prompts for a category that is not labelled in the image and those of them that were answered."""
    present = {(a["image_id"], a["category_id"]) for a in gt.dataset["annotations"]}
    rows = {i: [0, 0, 0, sum((i, c) not in present for c in gt.getCatIds()), 0] for i in gt.getImgIds()}
    verdicts, missed = judge(gt, live(preds, score_thr, max_instances))
    for p, kind, _, _ in verdicts:
        if kind != "crowd":
            rows[p["image_id"]][kind != "found"] += 1
    for a in missed:
        rows[a["image_id"]][2] += 1
    for i, _ in {(p["image_id"], p["category_id"]) for p, _, _, _ in verdicts} - present:
        rows[i][4] += 1
    return np.array(list(rows.values()))


RATES = {  # from the column sums of per_image
    "precision": lambda found, wrong, missed, absent, alarms: found / (found + wrong),
    "recall": lambda found, wrong, missed, absent, alarms: found / (found + missed),
    "F1": lambda found, wrong, missed, absent, alarms: 2 * found / (2 * found + wrong + missed),
    "false alarm rate": lambda found, wrong, missed, absent, alarms: alarms / absent,
}


def interval(rate, rows, minus=None):
    """95% percentile bootstrap interval of rate(column sums), drawing the rows (images or frames) again with replacement.

    With `minus`, the rows of a second model on the same images: the interval of the difference, both drawn alike.
    """
    draws = np.random.default_rng(0).multinomial(len(rows), np.full(len(rows), 1 / len(rows)), 2000)
    values = rate(*(draws @ rows).T) - (0 if minus is None else rate(*(draws @ minus).T))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def integrity(gt, preds, meta):
    """Counts over a whole export. All but records, pairs and pairs_without_record must be zero."""
    names = {c["id"]: clean(c["name"]) for c in gt.dataset["categories"]}  # the prompt that the server and the export make of the name
    images = set(gt.getImgIds())
    seen = {(p["image_id"], p["category_id"]) for p in preds}
    return {
        "records": len(preds),
        "prompt_is_not_the_category_name": sum(p["prompt"] != names.get(p["category_id"]) for p in preds),
        "meta_prompts_differ": int(meta["prompts"] != {str(c): n for c, n in names.items()}),
        "unknown_image_id": sum(p["image_id"] not in images for p in preds),
        "unknown_category_id": sum(p["category_id"] not in names for p in preds),
        "images_without_record": len(images - {i for i, _ in seen}),
        "pairs": len(images) * len(names),
        "pairs_without_record": sum((i, c) not in seen for i in images for c in names),
    }


def report(gt, preds, meta):
    """Print the whole of task 2 for one export. Returns its config name and per_image rows, to compare it with another export."""
    thr, cap = meta["live_score_thr"], meta["live_max_instances"]
    check, op, pt, rows = integrity(gt, preds, meta), operating_point(gt, preds, thr, cap), prompt_table(gt, preds, thr, cap), per_image(gt, preds, thr, cap)
    print(f"\n{meta['config']} on {meta['subset']}: {len(gt.getImgIds())} images, {len(gt.getCatIds())} categories")
    print("  export: " + ", ".join(f"{k} {v}" for k, v in check.items()))
    print(f"  above the live threshold {thr}, at most {cap} instances per prompt: {op['returned']} instances returned")
    print(f"    precision {op['precision']:.3f}, recall {op['recall']:.3f}, F1 {op['f1']:.3f} (found {op['found']}, missed {op['missed']}, mean IoU of found {op['mean_iou_of_found']:.3f})")
    print("    95% intervals over images: " + ", ".join(f"{name} {lo:.4f} to {hi:.4f}" for name, rate in RATES.items() for lo, hi in [interval(rate, rows)]))
    print("    wrong: " + ", ".join(f"{k} {v}" for k, v in op["wrong"].items()) + f"; in a crowd region and not counted: {op['in_crowd']}")
    print(f"    of the poor masks {op['poor_mask_on_crowd']} are on a crowd region; of the unlabelled {op['unlabelled_near_other']} cover an object of another category with IoU 0.1 to 0.5")
    print(f"    on a labelled object of the prompted category (found, duplicate or poor mask): {op['on_category']:.3f}")
    print(f"    on an object labelled as another category: {op['on_other_category']:.3f} from IoU 0.5 (wrong category), {op['near_other_category']:.3f} from IoU 0.1 (the yardstick of poor mask)")
    for c in op["confusion"][:10]:
        print(f"    prompt '{c['prompt']}' returned a '{c['object_is']}' {c['count']} times")
    print(f"  prompts by whether the category is labelled in the image: labelled and answered {pt['present_answered']}, labelled and silent {pt['present_silent']},")
    print(f"    not labelled and answered {pt['absent_answered']}, not labelled and silent {pt['absent_silent']}")
    print(f"    a prompt for a category that is not labelled in the image returns something: {pt['false_alarm_rate']:.4f}")
    print(f"      its {pt['false_alarm_instances']} instances: {pt['false_alarm_instances_on_other_category']} on an object labelled as another category (IoU 0.5 and up), the others on no labelled object")
    print(f"      prompts with such an instance: {pt['false_alarms_partly_on_other_category']}; with no other instance: {pt['false_alarms_only_on_other_category']}, the part of the rate that the labels contradict")
    print(f"    a prompt for a category that is labelled in the image returns nothing: {pt['silent_rate']:.4f}")
    print(f"    'nothing found' is right (the category is not labelled): {pt['nothing_found_is_right']:.4f}")
    print(f"    images with such a false alarm for at least one category: {pt['images_with_false_alarm']:.3f}; false alarms per image: {pt['false_alarms_per_image']:.3f}")
    print(f"    {'category':16}{'found':>7}{'missed':>7}{'wrong':>7}{'prec.':>7}{'recall':>7}   {'not labelled in':>15}{'answered':>9}{'rate':>7}")
    show = lambda value, of: f"{value:7.3f}" if of else f"{'-':>7}"  # no number where there is nothing to divide by
    for name, a in pt["per_category"].items():
        c = op["per_category"].get(name, {"found": 0, "missed": 0, "wrong": 0, "precision": 0.0, "recall": 0.0})
        scores = show(c["precision"], c["found"] + c["wrong"]) + show(c["recall"], c["found"] + c["missed"])
        print(f"    {name:16}{c['found']:7}{c['missed']:7}{c['wrong']:7}{scores}   {a['absent']:15}{a['answered']:9}{show(a['rate'], a['absent'])}")
    return meta["config"], rows


def sweep(gt, preds, meta):
    """One row per score threshold: what the live server would return with it, at its limit of instances per prompt.

    `silent_rate` and `false_alarm_rate` are those of prompt_table. `f1_gain` is F1 minus F1 at the live threshold of
    meta.json, with its 95% interval over images (both drawn alike). Where the labels are not exhaustive, an
    unlabelled answer may be a real object, and counting it as wrong pushes the best threshold up: `f1_judged` leaves
    these answers out, so the best threshold is expected between the best by `f1` and the best by `f1_judged`; with
    complete labels it is the best by `f1`.
    """
    cap = meta["live_max_instances"]
    now = per_image(gt, preds, meta["live_score_thr"], cap)
    rows = []
    for thr in THRESHOLDS:
        op, pt, images = operating_point(gt, preds, thr, cap), prompt_table(gt, preds, thr, cap), per_image(gt, preds, thr, cap)
        judged_wrong = sum(op["wrong"].values()) - op["wrong"]["unlabelled"]
        rows.append({
            **{k: op[k] for k in ("score_thr", "returned", "found", "missed", "precision", "recall", "f1")},
            "unlabelled": op["wrong"]["unlabelled"], "f1_judged": ratio(2 * op["found"], 2 * op["found"] + judged_wrong + op["missed"]),
            "silent_rate": pt["silent_rate"], "false_alarm_rate": pt["false_alarm_rate"],
            "f1_gain": op["f1"] - RATES["F1"](*now.sum(0)), "f1_gain_interval": interval(RATES["F1"], images, now),
        })  # fmt: skip
    return rows


def sweep_report(gt, preds, meta):
    """Print the sweep of one export, and the thresholds with the highest F1 and the highest F1 judged (of equal ones the lowest)."""
    rows = sweep(gt, preds, meta)
    print(f"\n{meta['config']} on {meta['subset']}: {len(gt.getImgIds())} images, at most {meta['live_max_instances']} instances per prompt, live threshold {meta['live_score_thr']}")
    print("  export: " + ", ".join(f"{k} {v}" for k, v in integrity(gt, preds, meta).items()))  # as in report(): shows an export scored against the wrong ground truth
    print("  unlab.: answers on no labelled object, wrong in F1 and left out of F1 judged; silent: a prompt for a category that is labelled in the image")
    print("  returns nothing; false alarm: one for a category that is not labelled returns something")
    print(f"  {'score_thr':>9}{'returned':>9}{'found':>7}{'missed':>7}{'prec.':>7}{'recall':>7}{'F1':>7}{'unlab.':>8}{'F1 judged':>10}{'silent':>8}{'false alarm':>12}   F1 minus F1 at the live threshold, 95% interval over images")
    for r in rows:
        print(
            f"  {r['score_thr']:9.2f}{r['returned']:9}{r['found']:7}{r['missed']:7}{r['precision']:7.3f}{r['recall']:7.3f}{r['f1']:7.3f}{r['unlabelled']:8}{r['f1_judged']:10.3f}"
            f"{r['silent_rate']:8.4f}{r['false_alarm_rate']:12.4f}   {r['f1_gain']:+.4f} ({r['f1_gain_interval'][0]:+.4f} to {r['f1_gain_interval'][1]:+.4f})"
        )
    best, judged = max(rows, key=lambda r: r["f1"]), max(rows, key=lambda r: r["f1_judged"])
    print(f"  highest F1 {best['f1']:.3f} at score_thr {best['score_thr']:.2f}; without the unlabelled answers {judged['f1_judged']:.3f} at score_thr {judged['score_thr']:.2f}")


def ask(url, results_dir, image, prompt, method):
    """One request to a running server: its request id and the stored records of the answer, which hold the masks."""
    import httpx

    body = httpx.post(f"{url}/v1/segment", files={"image": image}, data={"prompt": prompt, "method": method}, timeout=300).json()
    assert not body["error_code"] and body["prompt"] == clean(prompt), (prompt, body["prompt"], body["error_code"], body["error_message"])
    return body["request_id"], json.loads((Path(results_dir) / body["request_id"] / "records.json").read_text())


def agreement(a, b):
    """Two answers for the same frame: (every field but the prompt text equal, masks and scores equal, same number of instances, IoUs).

    One mask IoU per instance of either answer, with its best partner in the other answer; 0 when the other answer is empty.
    """
    identical = [{**r, "prompt": ""} for r in a] == [{**r, "prompt": ""} for r in b]
    same_masks = [(r["score"], r["segmentation"]) for r in a] == [(r["score"], r["segmentation"]) for r in b]
    if not a or not b:
        return identical, same_masks, len(a) == len(b), [0.0] * (len(a) + len(b))
    iou = mask_util.iou([r["segmentation"] for r in a], [r["segmentation"] for r in b], [0] * len(b))
    return identical, same_masks, len(a) == len(b), [float(v) for v in (*iou.max(1), *iou.max(0))]


def wording(gt, image_dir, url, results_dir, frames):
    """One row per reworded request, compared with the answer to the plain category name on the same frame and model."""
    images = gt.loadImgs(gt.getImgIds())
    rows = []
    for im in images[:: max(len(images) // frames, 1)][:frames]:
        image = (Path(image_dir) / im["file_name"]).read_bytes()
        for cid in sorted({a["category_id"] for a in gt.loadAnns(gt.getAnnIds(imgIds=im["id"]))}):
            name = clean(gt.cats[cid]["name"])
            for method in METHODS:
                plain_id, plain = ask(url, results_dir, image, name, method)
                for variant, word in WORDINGS.items():
                    request_id, recs = ask(url, results_dir, image, word(name), method)
                    identical, same_masks, same_count, ious = agreement(plain, recs)
                    rows.append({
                        "method": method, "variant": variant, "image_id": im["id"], "prompt": word(name), "plain_request": plain_id, "request": request_id,
                        "plain_instances": len(plain), "instances": len(recs), "identical": identical, "same_masks": same_masks, "same_count": same_count, "ious": ious,
                    })  # fmt: skip
    return rows


def wording_summary(rows):
    """Per model and wording, against the answer to the plain category name on the same frame and model.

    identical, same_masks and same_count are shares of all requests; a request that returns nothing both times counts
    as the same there. What a wording costs shows in the `answered` requests, whose plain name returned something:
    how many keep their number of instances and how many lose every instance, each share with its 95% interval over
    frames. The mean IoU is given per instance, where frames with many instances weigh more, and per request (the
    mean of the request's own mean IoU, over the requests with an instance in either answer).
    """
    groups = {}
    for r in rows:
        groups.setdefault((r["method"], r["variant"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        ious = [v for r in rs for v in r["ious"]]
        means = [sum(r["ious"]) / len(r["ious"]) for r in rs if r["ious"]]
        frames = {r["image_id"]: [0, 0, 0] for r in rs}  # per frame: answered, of them with the same count, of them with nothing left
        for r in rs:
            if r["plain_instances"]:
                frames[r["image_id"]][0] += 1
                frames[r["image_id"]][1] += r["same_count"]
                frames[r["image_id"]][2] += not r["instances"]
        frames = np.array(list(frames.values()))
        answered, kept, lost = (int(v) for v in frames.sum(0))
        out[key] = {
            "requests": len(rs), **{k: ratio(sum(r[k] for r in rs), len(rs)) for k in ("identical", "same_masks", "same_count")},
            "empty_both_times": sum(not r["plain_instances"] and not r["instances"] for r in rs), "gained": sum(not r["plain_instances"] and r["instances"] > 0 for r in rs),
            "answered": answered, "kept_count": kept, "lost": lost,
            "kept_count_interval": interval(lambda answered, kept, lost: kept / answered, frames), "lost_interval": interval(lambda answered, kept, lost: lost / answered, frames),
            "plain_instances": sum(r["plain_instances"] for r in rs), "reworded_instances": sum(r["instances"] for r in rs),
            "instances": len(ious), "mean_best_iou": ratio(sum(ious), len(ious)), "mean_best_iou_per_request": ratio(sum(means), len(means)),
        }  # fmt: skip
    return out


def wording_report(rows):
    """Print one line per reworded request, then the summary per model and wording."""
    for r in rows:
        print("\t".join(str(r[k]) for k in ("method", "variant", "image_id", "prompt", "plain_request", "request", "plain_instances", "instances", "identical", "same_masks")))
    for (method, variant), s in wording_summary(rows).items():
        share = lambda k: f"{s[k]} = {ratio(s[k], s['answered']):.3f} ({s[k + '_interval'][0]:.3f} to {s[k + '_interval'][1]:.3f})"
        print(
            f"{method} {variant}: {s['requests']} requests, identical {s['identical']:.3f}, same masks and scores {s['same_masks']:.3f}, "
            f"same instance count {s['same_count']:.3f}, empty both times {s['empty_both_times']}, answer gained from nothing {s['gained']}"
        )
        print(f"    of the {s['answered']} requests whose plain name returned something: same instance count {share('kept_count')}, every instance lost {share('lost')}; 95% intervals over frames")
        print(
            f"    instances {s['plain_instances']} with the plain name, {s['reworded_instances']} with this wording; mean best-match mask IoU "
            f"{s['mean_best_iou']:.3f} per instance ({s['instances']}), {s['mean_best_iou_per_request']:.3f} per request"
        )


if __name__ == "__main__":
    if sys.argv[1] == "wording":
        wording_report(wording(load_ground_truth(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])))
    elif sys.argv[1] == "sweep":
        gt = load_ground_truth(sys.argv[2])
        for folder in sys.argv[3:]:
            sweep_report(gt, *load_predictions(folder, gt))
    else:
        gt = load_ground_truth(sys.argv[1])
        done = [report(gt, *load_predictions(folder, gt)) for folder in sys.argv[2:]]
        for config, rows in done[1:]:
            first = done[0][1]
            parts = [f"{name} {rate(*first.sum(0)) - rate(*rows.sum(0)):+.4f} ({lo:+.4f} to {hi:+.4f})" for name, rate in RATES.items() for lo, hi in [interval(rate, first, rows)]]
            print(f"\n{done[0][0]} minus {config}, with 95% intervals over images: " + ", ".join(parts))
