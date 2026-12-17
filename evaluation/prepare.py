"""Turn the downloaded datasets into the COCO-format ground truth files that the export and the scoring read.

    python -m evaluation.prepare DATA_DIR

Writes DATA_DIR/sunrgbd/gt_val.json, DATA_DIR/sunrgbd/gt_train.json (the development set: the thresholds are chosen
on it) and DATA_DIR/coco/gt_val500.json. Where the data comes from: the README, Server evaluation.
"""

import json
import sys
from pathlib import Path

SUN_NAMES = {"refridgerator": "refrigerator"}  # spelling in the SUN-RGBD-IS file
COCO_IMAGES = 500


def sunrgbd(data, split="val"):
    """SUN RGB-D, Kinect v2, one split: clean the category names and drop categories without any instance."""
    src = json.loads((data / f"sunrgbd/annotations/instances_{split}.json").read_text())
    used = {a["category_id"] for a in src["annotations"]}
    out = {
        "images": [{k: im[k] for k in ("id", "file_name", "width", "height")} for im in src["images"]],
        "categories": [{"id": c["id"], "name": SUN_NAMES.get(c["name"].strip(), c["name"].strip())} for c in src["categories"] if c["id"] in used],
        "annotations": src["annotations"],
    }
    (data / f"sunrgbd/gt_{split}.json").write_text(json.dumps(out))
    return out


def coco(data):
    """COCO val2017: the lowest-numbered images that have an object, each flagged if it is also a Visual Genome image.

    SAM 3 lists Visual Genome in its training data, so results are reported for both groups.
    """
    src = json.loads((data / "coco/annotations/instances_val2017.json").read_text())
    genome = {im["coco_id"] for im in json.loads((data / "coco/image_data.json").read_text()) if im["coco_id"]}
    with_object = {a["image_id"] for a in src["annotations"] if not a["iscrowd"]}
    images = sorted((im for im in src["images"] if im["id"] in with_object), key=lambda im: im["id"])[:COCO_IMAGES]
    ids = {im["id"] for im in images}
    out = {
        "images": [{**{k: im[k] for k in ("id", "file_name", "width", "height")}, "in_visual_genome": im["id"] in genome} for im in images],
        "categories": [{"id": c["id"], "name": c["name"]} for c in src["categories"]],
        "annotations": [a for a in src["annotations"] if a["image_id"] in ids],
    }
    (data / "coco/gt_val500.json").write_text(json.dumps(out))
    return out


if __name__ == "__main__":
    data = Path(sys.argv[1])
    for name, make in (("sunrgbd/gt_val.json", sunrgbd), ("sunrgbd/gt_train.json", lambda data: sunrgbd(data, "train")), ("coco/gt_val500.json", coco)):
        gt = make(data)
        print(f"{name}: {len(gt['images'])} images, {len(gt['categories'])} categories, {len(gt['annotations'])} annotations")
