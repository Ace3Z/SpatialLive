"""Loading shared by the evaluation scripts."""

import contextlib
import io
import json
from pathlib import Path

from pycocotools.coco import COCO


def load_ground_truth(path):
    """A COCO-format ground truth file as a pycocotools COCO object, without its printing."""
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(path))
    assert 0 not in gt.anns, "pycocotools never matches a ground truth annotation whose id is 0: number them from 1"
    return gt


def load_predictions(folder, gt):
    """(records, meta) of one export folder, checked against the ground truth: known ids and the right mask size."""
    folder = Path(folder)
    preds, meta = json.loads((folder / "predictions.json").read_text()), json.loads((folder / "meta.json").read_text())
    sizes = {im["id"]: [im["height"], im["width"]] for im in gt.dataset["images"]}
    categories = {c["id"] for c in gt.dataset["categories"]}
    for p in preds:
        assert p["image_id"] in sizes and p["category_id"] in categories, f"unknown image or category in {folder}: {p['image_id']}, {p['category_id']}"
        assert p["segmentation"]["size"] == sizes[p["image_id"]], f"mask size differs from its image in {folder}: image {p['image_id']}"
    return preds, meta
