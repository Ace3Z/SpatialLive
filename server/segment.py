"""Text-prompted instance segmentation with SAM 3, and the properties of each instance.

A point, box or area picks an object without naming it; name() then names it from the prompt-free YOLOE vocabulary,
when ultralytics and its weights are there (YOLOE_NAMES=0 turns it off). Without them such objects keep the name of the
prompt kind.
"""

import contextlib
import io
import json
import os
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

DATA = Path(os.environ.get("SEG_DATA", Path(__file__).resolve().parents[2]))  # default: the folder that holds the repo
W2C_FILE = DATA / "data/colornaming/ColorNaming/w2c.txt"
WEIGHTS = DATA / "weights"
YOLOE_PF_WEIGHTS = "yoloe-26x-seg-pf.pt"  # prompt-free: YOLOE-26x with its own vocabulary of 4,585 names

COLORS = ["black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"]  # w2c column order
PALETTE = [(60, 76, 231), (219, 152, 52), (113, 204, 46), (15, 196, 241), (182, 89, 155), (34, 126, 230), (156, 188, 26), (94, 73, 52)]  # BGR
DEDUP_MASK_IOU = 0.5
MAX_PER_PROMPT = 100
# name() accepts a prompt-free detection as the name of a mask only above both. Lower, walls and close views get scene
# names such as "biology laboratory" or "close-up" (IoU 0.3-0.5, or confidence about 0.1)
NAME_MIN_IOU = 0.6
NAME_MIN_CONF = 0.25

W2C = None  # (32768, 11) colour-name probabilities, row = R//8 + 32*(G//8) + 1024*(B//8)
CONFIG = ()  # (config name, model version), filled by load_models()
_models = {}


def load_colours():
    """Load the colour naming table. Enough for describe() on given masks, without any model."""
    global W2C
    W2C = np.loadtxt(W2C_FILE, dtype=np.float32)[:, 3:]
    name = lambda r, g, b: COLORS[int(W2C[r // 8 + 32 * (g // 8) + 1024 * (b // 8)].argmax())]
    assert [name(255, 0, 0), name(0, 0, 255), name(255, 255, 255), name(0, 0, 0)] == ["red", "blue", "white", "black"], W2C_FILE


def load_models():
    """Load the colour table and SAM 3 once, and warm it up. SAM 3 needs HF_TOKEN for its gated weights."""
    global CONFIG
    load_colours()

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    with torch.autocast("cuda", dtype=torch.bfloat16):
        _models["sam3"] = Sam3Processor(build_sam3_image_model(checkpoint_path=os.environ.get("SAM3_CHECKPOINT"), enable_inst_interactivity=True))  # local sam3.pt, else download from HF
    commit = json.loads(metadata.distribution("sam3").read_text("direct_url.json") or "{}").get("vcs_info", {}).get("commit_id", "unknown")
    CONFIG = ("sam3-meta-bf16", f"facebookresearch/sam3@{commit[:7]} facebook/sam3:sam3.pt")
    segment(Image.new("RGB", (640, 480)), "object", 0.5, 1)
    load_namer()


def load_namer():
    """Load the prompt-free YOLOE for name(), if it can be had; the server runs without it."""
    if os.environ.get("YOLOE_NAMES", "1") == "0":
        return
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # ultralytics would pip install a package on an upload it cannot open
    try:
        import ultralytics

        WEIGHTS.mkdir(parents=True, exist_ok=True)
        with contextlib.chdir(WEIGHTS):  # ultralytics looks for (and downloads) weights in the cwd
            _models["yoloe_pf"] = ultralytics.YOLOE(YOLOE_PF_WEIGHTS).to("cuda")
            name(Image.new("RGB", (640, 480)), np.zeros((480, 640), bool))
    except Exception as e:  # no ultralytics, no weights, no download: objects keep the prompt kind as their name
        _models.pop("yoloe_pf", None)
        print(f"YOLOE naming off ({type(e).__name__}: {e})", flush=True)


def pick_name(mask, detections, confidences, names):
    """The name of the detection mask that overlaps `mask` ([H, W] bool) best, or None.

    `detections` [N, H, W] bool, with their confidences and names. The best IoU wins if it is at least NAME_MIN_IOU and
    that detection's confidence at least NAME_MIN_CONF; a tie goes to the earlier detection.
    """
    if len(detections) == 0 or not mask.any():
        return None
    inter = (detections & mask).sum((1, 2))
    iou = inter / np.maximum((detections | mask).sum((1, 2)), 1)
    best = int(np.argmax(iou))
    return names[best] if iou[best] >= NAME_MIN_IOU and confidences[best] >= NAME_MIN_CONF else None


@torch.inference_mode()
def name(image, mask):
    """A category name for one mask ([H, W] bool) of a PIL RGB image from YOLOE's prompt-free vocabulary, or None.

    SAM 3 does not name what a point, box or area picks; this runs the prompt-free YOLOE on the same image and takes the
    name of its detection that matches the mask (pick_name()). None when YOLOE is not loaded.
    """
    model = _models.get("yoloe_pf")
    if model is None:
        return None
    # SAM 3's loader turns TF32 matmul on for the whole process; YOLOE masks lose a few boundary pixels with it
    tf32, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, False
    try:
        r = model.predict(image, conf=NAME_MIN_CONF, iou=0.7, max_det=MAX_PER_PROMPT, retina_masks=True, device=0, verbose=False)[0]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    if r.masks is None:
        return None
    names = [model.names[int(c)] for c in r.boxes.cls.tolist()]
    return pick_name(mask, (r.masks.data > 0.5).cpu().numpy(), r.boxes.conf.cpu().numpy(), names)


def _sam3(image, prompt, score_thr):
    proc = _models["sam3"]
    # segment() applies the exact threshold. The processor gets a lower one: it compares in bfloat16, where 0.3 is 0.3008
    # (the 0.99), and a score counts as it is reported, rounded to 4 decimals (the 0.00005)
    proc.confidence_threshold = 0.99 * (score_thr - 0.00005)
    with torch.autocast("cuda", dtype=torch.bfloat16):  # SAM 3's own code only runs under bf16 autocast
        if _models.get("sam3_image") is not image:  # the image embedding is half the cost: keep it for more prompts on this image
            _models["sam3_image"], _models["sam3_state"] = image, proc.set_image(image)
        out = proc.set_text_prompt(state=_models["sam3_state"], prompt=prompt)
    return out["masks"].squeeze(1), out["scores"].float()


def dedup(masks, iou_thr=DEDUP_MASK_IOU):
    """Indices to keep, greedy in the given order: drop empty masks and masks whose IoU with a kept one is above iou_thr."""
    m = masks.flatten(1).float()
    area = m.sum(1)
    inter = m @ m.T
    iou = (inter / (area[:, None] + area[None, :] - inter).clamp(min=1)).cpu().numpy()
    area = area.cpu().numpy()
    kept = []
    for i in range(len(area)):
        if area[i] > 0 and all(iou[i, j] <= iou_thr for j in kept):
            kept.append(i)
    return kept


@torch.inference_mode()
def segment(image, prompt, score_thr, max_instances):
    """Instances of `prompt` in a PIL RGB image: (masks [N, H, W] bool, scores [N]), best first.

    Score (to 4 decimals) above score_thr, sort by score, keep 100, drop duplicates, cap at max_instances.
    """
    masks, scores = _sam3(image, prompt, score_thr)
    keep = [i for i, s in enumerate(scores.tolist()) if round(s, 4) > score_thr]  # the threshold holds for the score as records() reports it
    masks, scores = masks[keep], scores[keep]
    order = torch.argsort(scores, descending=True, stable=True)[:MAX_PER_PROMPT]
    masks, scores = masks[order], scores[order]
    kept = dedup(masks)[:max_instances]
    return masks[kept].cpu().numpy(), scores[kept].cpu().numpy()


@torch.inference_mode()
def segment_spatial(image, spatial):
    """The one object that a point, box or traced area picks out in a PIL RGB image: (masks [N, H, W] bool, scores [N]),
    N = 0 or 1.

    Uses SAM 3's interactive predictor (the SAM 1 task) on the same image embedding as text prompts. `spatial` is a
    checked prompt: {"kind": "point", "point_px": [x, y]}, {"kind": "box", "box_xywh": [x, y, w, h]} or
    {"kind": "polygon", "polygon_xy": [x0, y0, x1, y1, ...]}, in pixels. A point is ambiguous (part or whole), so SAM
    proposes three masks and the one with the best predicted quality is kept. An area is asked as its bounding box plus
    a click on its most interior pixel. The score is SAM's predicted mask quality, not a detection confidence.
    """
    proc = _models["sam3"]
    kind = spatial["kind"]
    if kind == "point":
        prompt = {"point_coords": np.array([spatial["point_px"]], np.float32), "point_labels": np.array([1]), "multimask_output": True}
    elif kind == "box":
        x, y, w, h = spatial["box_xywh"]
        prompt = {"box": np.array([x, y, x + w, y + h], np.float32), "multimask_output": False}
    else:
        outline = np.array(spatial["polygon_xy"], np.int32).reshape(-1, 2)
        area = cv2.fillPoly(np.zeros((image.height, image.width), np.uint8), [outline], 1)
        y, x = np.unravel_index(np.argmax(cv2.distanceTransform(area, cv2.DIST_L2, 5)), area.shape)
        (x0, y0), (x1, y1) = outline.min(0), outline.max(0)
        prompt = {"point_coords": np.array([[x, y]], np.float32), "point_labels": np.array([1]),
                  "box": np.array([x0, y0, x1, y1], np.float32), "multimask_output": False}  # fmt: skip
    with torch.autocast("cuda", dtype=torch.bfloat16):  # SAM 3's own code only runs under bf16 autocast
        if _models.get("sam3_image") is not image:  # shared with text prompts on the same image
            _models["sam3_image"], _models["sam3_state"] = image, proc.set_image(image)
        masks, scores, _ = proc.model.predict_inst(_models["sam3_state"], **prompt)
    best = int(np.argmax(scores))
    mask = np.asarray(masks[best]) > 0
    if not mask.any():
        return np.zeros((0, image.height, image.width), bool), np.zeros(0, np.float32)
    return mask[None], np.array([scores[best]], np.float32)


def describe(rgb, mask):
    """Geometry and colour of one instance mask ([H, W] bool) in an RGB array."""
    ys, xs = np.nonzero(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    crop = mask[y0:y1, x0:x1]
    # exact Euclidean distance to the nearest pixel outside the mask. Everything beyond the box is outside (the image
    # border counts as outside too), so the box with a 1 px rim gives the same values as the whole image
    dist = cv2.distanceTransform(np.pad(crop, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    # a squared pixel distance is a whole number. OpenCV's last bit changes from call to call, and with it the argmax
    # exact while the anchor radius is under about 1,000 px; beyond that the anchor is right but may not repeat
    dist = np.sqrt(np.rint(dist.astype(np.float64) ** 2))
    ay, ax = np.unravel_index(int(dist.argmax()), dist.shape)
    # up to 8 more interior points, spread out by farthest-point sampling
    cand = np.argwhere(dist >= max(2.0, 0.3 * dist.max()))[:, ::-1]  # (x, y) in the box
    cand = cand[:: max(1, len(cand) // 4000)]
    chosen = [np.array([ax, ay])]
    d = np.full(len(cand), np.inf)
    for _ in range(min(8, len(cand) - 1)):
        d = np.minimum(d, np.linalg.norm(cand - chosen[-1], axis=1))
        chosen.append(cand[int(d.argmax())])
    inner = dist >= 4  # about 3 px off the edge, where colours of the neighbours bleed in
    px = rgb[y0:y1, x0:x1][inner if inner.sum() >= 0.5 * crop.sum() else crop]
    bins = np.bincount(px[:, 0] // 8 + 32 * (px[:, 1] // 8).astype(np.int32) + 1024 * (px[:, 2] // 8).astype(np.int32), minlength=len(W2C))
    top = np.argsort(-(bins @ W2C))  # summed name probabilities over the pixels
    return {
        "bbox_xywh": [x0, y0, x1 - x0, y1 - y0],
        "area_px": int(crop.sum()),
        "anchor_px": [x0 + int(ax), y0 + int(ay)],
        "anchor_radius_px": round(float(dist[ay, ax]), 1),
        "samples_px": [int(v) for pt in chosen[1:] for v in (pt[0] + x0, pt[1] + y0)],
        "color": COLORS[top[0]],
        "color_top2": COLORS[top[1]],
        "color_rgb": [int(v) for v in np.median(px, axis=0)],
    }


def records(image, masks, scores, prompt):
    """One record per instance; instance_id is the rank, 1 = highest score."""
    rgb = np.asarray(image)
    return [{"instance_id": i + 1, "prompt": prompt, "score": round(float(s), 4), **describe(rgb, m)} for i, (m, s) in enumerate(zip(masks, scores))]


def badges(recs, size):
    """Where render() draws the number of each instance in a picture of `size` (width, height): ([(x, y)], radius).

    At the anchor, unless a number drawn before is in the way: then at the anchor or sample point farthest from those.
    """
    rad = round(18 * min(1.0, max(0.5, size[0] / 1280)))  # a narrower picture gets a smaller badge, down to half
    placed = []
    for r in recs:
        spots = [r["anchor_px"]] + [r["samples_px"][i : i + 2] for i in range(0, len(r["samples_px"]), 2)]
        spots = [tuple(min(max(v, rad + 2), n - rad - 3) for v, n in zip(p, size)) for p in spots]  # the whole badge stays inside
        placed.append(max(spots, key=lambda p: min([np.hypot(p[0] - q[0], p[1] - q[1]) for q in placed] + [2 * rad + 4])))
    return placed, rad


def render(image, masks, recs):
    """Annotated JPEG and 8-bit label PNG as bytes. Larger masks are painted first, so the smaller one wins an overlap."""
    vis = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    label = np.zeros(vis.shape[:2], np.uint8)
    for i in np.argsort([-r["area_px"] for r in recs], kind="stable"):
        c = np.array(PALETTE[(recs[i]["instance_id"] - 1) % len(PALETTE)], np.float32)
        vis[masks[i]] = (0.5 * vis[masks[i]] + 0.5 * c).astype(np.uint8)
        cv2.drawContours(vis, cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, c.tolist(), 2)
        label[masks[i]] = recs[i]["instance_id"]
    spots, rad = badges(recs, image.size)
    scale, thick = 0.8 * rad / 18, max(1, round(rad / 9))
    for r, (x, y) in zip(recs, spots):
        t = str(r["instance_id"])
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.circle(vis, (x, y), rad, (0, 0, 0), -1)
        cv2.circle(vis, (x, y), rad, (255, 255, 255), thick)
        cv2.putText(vis, t, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    png = io.BytesIO()
    Image.fromarray(label, mode="L").save(png, format="PNG")
    return cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), png.getvalue()


def rle(mask):
    """COCO compressed RLE of one mask, JSON-safe. size is [height, width]."""
    from pycocotools import mask as mask_util

    r = mask_util.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in r["size"]], "counts": r["counts"].decode("ascii")}
