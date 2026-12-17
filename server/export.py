"""Offline export for evaluation: run SAM 3 over a set of images, with every category as its own prompt.

    python -m server.export IMAGES_JSON IMAGE_DIR SUBSET

IMAGES_JSON is in COCO form with "images" and "categories"; a COCO annotation file works as it is.
Writes <data folder>/predictions/<config>_<subset>_<YYYYMMDD>/ with predictions.json and meta.json, the records of
server/segment.py; evaluation/ scores them.
"""

import argparse
import json
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from server import app
from server import segment as seg

SCORE_THR = 0.001  # far below the live threshold, so that average precision can be computed


def export(images_json, image_dir, subset, out_root=None):
    """Segment every (image, category) pair and write one folder. Returns the folder."""
    spec = json.loads(Path(images_json).read_text())
    prompts = {c["id"]: app.clean(c["name"]) for c in spec["categories"]}  # the prompt that the live server makes of the name
    load = lru_cache(maxsize=256)(lambda name: Image.open(Path(image_dir) / name).convert("RGB"))
    pairs = [(im, cid) for im in spec["images"] for cid in prompts]

    start = time.time()
    preds = []  # everything stays in memory until the end; write per image once a run no longer fits
    for i, (im, cid) in enumerate(pairs):
        if i % 500 == 0:
            print(f"sam3: {i}/{len(pairs)} image-prompt pairs, {len(preds)} records, {time.time() - start:.0f} s", flush=True)
        image = load(im["file_name"])
        if (image.width, image.height) != (im["width"], im["height"]):  # a wrong size would score zero without any error
            raise ValueError(f"{im['file_name']} is {image.width}x{image.height}, but {images_json} says {im['width']}x{im['height']}")
        masks, scores = seg.segment(image, prompts[cid], SCORE_THR, seg.MAX_PER_PROMPT)
        for r, m in zip(seg.records(image, masks, scores, prompts[cid]), masks):
            preds.append({
                "image_id": im["id"], "category_id": cid, "score": r["score"], "segmentation": seg.rle(m),
                "instance_id": r["instance_id"], "prompt": r["prompt"], "bbox_xywh": r["bbox_xywh"], "area_px": r["area_px"],
                "color": r["color"], "color_top2": r["color_top2"], "color_rgb": r["color_rgb"],
            })  # fmt: skip
    preds.sort(key=lambda p: (p["image_id"], p["category_id"], p["instance_id"]))

    config, model_version = seg.CONFIG
    folder = Path(out_root or seg.DATA / "predictions") / f"{config}_{subset}_{time.strftime('%Y%m%d')}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "predictions.json").write_text("[\n" + ",\n".join(json.dumps(p) for p in preds) + "\n]\n")
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:  # no git where it runs, as in a container
            return ""
    commit = (git("rev-parse", "--short", "HEAD") or "unknown") + ("+changes" if git("status", "--porcelain", "--", ".") else "")  # server/ differs from the commit
    (folder / "meta.json").write_text(json.dumps({
        "config": config, "method": "sam3", "model_version": model_version, "torch": torch.__version__, "repo_commit": commit,
        "subset": subset, "images_json": Path(images_json).name, "images": len(spec["images"]), "records": len(preds),
        "protocol": "every category as its own prompt, one prompt per call",
        "score_thr": SCORE_THR, "max_per_prompt": seg.MAX_PER_PROMPT, "mask_thr": 0.5, "dedup_mask_iou": seg.DEDUP_MASK_IOU,
        "live_score_thr": app.SCORE_THR, "live_max_instances": app.MAX_INSTANCES,
        "prompts": {str(cid): p for cid, p in prompts.items()}, "seconds": round(time.time() - start, 1),
    }, indent=1))  # fmt: skip
    return folder


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images_json")
    ap.add_argument("image_dir")
    ap.add_argument("subset", help="a name for this set of images, for example dev or final")
    a = ap.parse_args()
    seg.load_models()
    print(export(a.images_json, a.image_dir, a.subset))
