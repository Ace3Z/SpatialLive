"""HTTP API v1 of the segmentation server.

Real models:  uvicorn server.app:app   (needs the GPU environment, see requirements.txt)
No GPU:       uvicorn server.mock:app  (always answers with unity/Assets/Resources/Capture/Chair/response.json)
Live tracking of selected instances: ws /v1/track (server/live.py, EdgeTAM)
SAM 3 detections for the live ask server: POST /v1/detect
"""

import base64
import io
import json
import re
import secrets
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image
from starlette.exceptions import HTTPException

API_VERSION = "1.0"
METHODS = ("sam3",)
DEFAULT_METHOD = "sam3"
SCORE_THR = 0.5  # chosen on the SUN RGB-D training split
MAX_INSTANCES = 50
MAX_UPLOAD_BYTES = 20 * 2**20
MAX_SIDE = 4096
# segmentation_prompt kinds, the field with their pixel values, and the prompt they answer under. The JSON is the one the
# Quest client sends, for example {"kind": "point", "point_px": [640, 480]}.
SPATIAL = {"point": ("point_px", "point"), "box": ("box_xywh", "box"), "polygon": ("polygon_xy", "area")}
MAX_POLYGON_POINTS = 2048
REQUEST_ID = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{6}")
EXAMPLE = Path(__file__).resolve().parents[1] / "unity/Assets/Resources/Capture/Chair/response.json"
# two short word lists stand in for a dictionary, so a last word on neither is cut by its ending, right or
# wrong; add a word when one turns up.
# Endings of a last word that stays as it is: not a plural, or a plural that names a single thing
NOT_A_PLURAL = (
    "ss", "us", "is", "'s", "’s", "scissors", "glasses", "goggles", "binoculars", "headphones", "earphones", "pants", "jeans", "shorts",
    "trousers", "tights", "overalls", "pajamas", "pyjamas", "clothes", "spectacles", "pliers", "tongs", "tweezers", "shears", "stairs",
    "goods", "lens", "canvas", "atlas", "christmas", "series", "species", "rhinoceros", "triceratops", "thermos", "electronics", "news",
    "forceps", "briefs", "boxers", "slacks", "specs", "undies", "billiards", "grits",
)  # fmt: skip
# plurals that the endings in clean() get wrong or leave as they are
ODD_PLURALS = {
    "shelves": "shelf", "bookshelves": "bookshelf", "knives": "knife", "leaves": "leaf", "loaves": "loaf", "scarves": "scarf",
    "buses": "bus", "cactuses": "cactus", "cacti": "cactus", "lenses": "lens", "potatoes": "potato", "tomatoes": "tomato", "mangoes": "mango",
    "cookies": "cookie", "brownies": "brownie", "smoothies": "smoothie", "beanies": "beanie", "hoodies": "hoodie", "neckties": "necktie",
    "bowties": "bowtie", "tvs": "tv", "people": "person", "men": "man", "women": "woman", "children": "child", "mice": "mouse",
    "feet": "foot", "teeth": "tooth", "canvases": "canvas", "thermoses": "thermos", "styluses": "stylus", "dominoes": "domino",
    "sharpies": "sharpie", "plushies": "plushie", "onesies": "onesie", "veggies": "veggie", "movies": "movie", "selfies": "selfie",
    "zombies": "zombie", "calories": "calorie", "collies": "collie", "genies": "genie", "goalies": "goalie", "talkies": "talkie",
    "walkie-talkies": "walkie-talkie", "magpies": "magpie", "viruses": "virus", "gases": "gas", "atlases": "atlas", "irises": "iris",
    "octopuses": "octopus", "walruses": "walrus", "minibuses": "minibus", "crocuses": "crocus", "ficuses": "ficus", "hibiscuses": "hibiscus",
    "abacuses": "abacus", "apparatuses": "apparatus", "trellises": "trellis", "busses": "bus", "wolves": "wolf", "calves": "calf",
    "halves": "half", "hooves": "hoof", "wives": "wife", "elves": "elf", "dwarves": "dwarf", "heroes": "hero", "mosquitoes": "mosquito",
    "volcanoes": "volcano", "echoes": "echo", "avocadoes": "avocado", "quiches": "quiche", "brioches": "brioche", "mustaches": "mustache",
    "mousses": "mousse", "quizzes": "quiz", "tornadoes": "tornado", "torpedoes": "torpedo", "buffaloes": "buffalo", "zeroes": "zero",
    "cargoes": "cargo", "frescoes": "fresco", "niches": "niche", "caches": "cache", "moustaches": "moustache", "fetuses": "fetus",
    "circuses": "circus", "hippopotamuses": "hippopotamus", "gasses": "gas", "birdies": "birdie", "barbies": "barbie", "chillies": "chilli",
    "wharves": "wharf", "pocketknives": "pocketknife", "headscarves": "headscarf", "matrices": "matrix",
}  # fmt: skip


def blank():
    """Every field of a response at its default. Errors use the same shape, so Unity parses one class."""
    return {
        "api_version": API_VERSION, "request_id": "", "cached": False, "method": "", "config": "", "model_version": "",
        "prompt": "", "image_width": 0, "image_height": 0, "score_thr": 0.0, "dedup_mask_iou": 0.0, "instances": [],
        "annotated_jpg_b64": "", "label_png_b64": "",
        "timings_ms": {"decode": 0.0, "inference": 0.0, "postprocess": 0.0, "encode": 0.0, "total": 0.0},
        "capture": "", "error_code": "", "error_message": "",
    }  # fmt: skip


class ApiError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


def error(status, code, message):
    return JSONResponse({**blank(), "error_code": code, "error_message": message}, status_code=status)


def spatial_prompt(text, width, height):
    """The checked segmentation_prompt for an image of this size, or ApiError 400."""
    try:
        spatial = json.loads(text)
        kind = spatial["kind"]
        field = SPATIAL[kind][0]
        values = spatial[field]
    except (ValueError, TypeError, KeyError):
        raise ApiError(400, "BAD_REQUEST", "segmentation_prompt must be JSON with kind point, box or polygon and its pixel values") from None
    if not isinstance(values, list) or not values or not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        raise ApiError(400, "BAD_REQUEST", f"{field} must be a list of whole pixel values")
    xs, ys = values[0::2], values[1::2]
    if kind == "box":
        if len(values) != 4 or values[2] < 1 or values[3] < 1:
            raise ApiError(400, "BAD_REQUEST", "box_xywh must be x, y, width, height with width and height at least 1")
        xs, ys = [values[0], values[0] + values[2] - 1], [values[1], values[1] + values[3] - 1]
    elif len(values) % 2 or not (len(values) == 2 if kind == "point" else 3 <= len(values) // 2 <= MAX_POLYGON_POINTS):
        raise ApiError(400, "BAD_REQUEST", "point_px must be x, y" if kind == "point" else f"polygon_xy must be 3 to {MAX_POLYGON_POINTS} x, y pairs")
    if min(xs) < 0 or min(ys) < 0 or max(xs) >= width or max(ys) >= height:
        raise ApiError(400, "BAD_REQUEST", f"{field} must lie inside the {width} x {height} image")
    return {"kind": kind, field: values}


def clean(prompt):
    """The prompt as SAM 3 gets it: the bare name of the thing in lower case, its last word in the singular.

    SAM 3 finds less for "chairs", "a chair", "these chairs" or "chair." than for "chair".
    English only. Quotes and .,;:!? around the prompt go, and a leading article or pointing word.
    After "of", "and", "with" and the like the last word is not the thing asked for and stays. A last word in
    ODD_PLURALS gets its singular from there. Any other stays when it has up to 3 letters or ends like a word of
    NOT_A_PLURAL (so skis and wine glasses stay too), and is cut when it ends in s, also a name or a word that the
    rule for its ending gets wrong. A word cut wrongly finds less than its plural did ("buse" finds no bus): such
    a word belongs in ODD_PLURALS.
    """
    prompt = re.sub(r"^((all the|a|an|the|this|that|these|those|some) )+", "", " ".join(prompt.lower().split()).strip(" .,;:!?\"'“”‘’"))
    head, space, word = prompt.rpartition(" ")
    if {"of", "and", "or", "with", "for", "in", "on", "&"} & set(head.split()):
        return prompt
    if word in ODD_PLURALS:
        word = ODD_PLURALS[word]
    elif len(word) > 3 and word.endswith("s") and not word.endswith(NOT_A_PLURAL):
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith(("sses", "shes", "ches", "xes")):
            word = word[:-2]
        else:
            word = word[:-1]
    return head + space + word


def create_app(mock=False):
    gpu = threading.Lock()  # one request on the GPU at a time

    @asynccontextmanager
    async def lifespan(app):
        if mock:
            with tempfile.TemporaryDirectory(prefix="segmentation-mock-") as folder:
                app.state.results = Path(folder)
                yield
        else:
            from server import segment  # torch and SAM 3 are only needed by the real server

            segment.load_models()
            app.state.seg, app.state.results = segment, segment.DATA / "results"
            yield

    # redirect_slashes off: /v1/segment/ is an unknown path like any other, not an empty redirect
    app = FastAPI(title="SpatialLive segmentation server", version=API_VERSION, lifespan=lifespan, redirect_slashes=False)
    app.add_exception_handler(ApiError, lambda request, e: error(e.status, e.code, e.message))
    app.add_exception_handler(RequestValidationError, lambda request, e: error(400, "BAD_REQUEST", "image and a prompt or segmentation_prompt are required"))
    app.add_exception_handler(HTTPException, lambda request, e: error(e.status_code, "NOT_FOUND" if e.status_code == 404 else "BAD_REQUEST", str(e.detail)))
    app.add_exception_handler(Exception, lambda request, e: error(500, "SERVER_ERROR", f"{type(e).__name__}: {e}"))  # model or storage fault

    @app.get("/v1/health")
    def health():
        return {"api_version": API_VERSION, "ready": True, "default_method": DEFAULT_METHOD, "methods": list(METHODS)}

    @app.post("/v1/segment")
    def segment(image: UploadFile = File(...), prompt: str = Form(""), method: str = Form(""), capture: str = Form(""),
                segmentation_prompt: str = Form("")):  # fmt: skip
        t0 = time.perf_counter()
        raw = image.file.read(MAX_UPLOAD_BYTES + 1)
        prompt, method, spatial = clean(prompt), method.strip().lower() or DEFAULT_METHOD, segmentation_prompt.strip()
        if not spatial and not 1 <= len(prompt) <= 64:
            raise ApiError(400, "BAD_REQUEST", "prompt must be 1 to 64 characters")
        if method not in METHODS:
            raise ApiError(400, "BAD_REQUEST", f"method must be one of {', '.join(METHODS)}")
        try:
            img = Image.open(io.BytesIO(raw))
            kind = {"JPEG": "jpg", "MPO": "jpg", "PNG": "png"}[img.format]  # MPO: a JPEG with a second embedded picture
            if len(raw) > MAX_UPLOAD_BYTES or max(img.size) > MAX_SIDE:
                raise ValueError("too large")
            img = img.convert("RGB")
        except Exception:
            raise ApiError(400, "BAD_IMAGE", f"image must be a JPEG or PNG, at most {MAX_SIDE} px per side and 20 MB") from None
        if spatial:
            # A point, box or area picks one object; the answer is named after the kind unless a prompt names it
            spatial = spatial_prompt(spatial, img.width, img.height)
            named = bool(prompt)
            prompt = prompt[:64] or SPATIAL[spatial["kind"]][1]
        request_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + secrets.token_hex(3)
        folder = app.state.results / request_id

        if mock:
            example = json.loads(EXAMPLE.read_text())  # the chair example, whatever was sent
            body = {
                **example, "request_id": request_id, "method": method, "config": "mock", "model_version": "mock", "prompt": prompt,
                "instances": [{**r, "prompt": prompt} for r in example["instances"]], "capture": capture,
            }  # fmt: skip
            stored = None
        else:
            seg = app.state.seg
            t1 = time.perf_counter()
            with gpu:
                t2 = time.perf_counter()  # waiting for the GPU counts towards total only
                if spatial:
                    masks, scores = seg.segment_spatial(img, spatial)
                    # without a prompt to name it, the instance takes the prompt-free YOLOE name when there is one
                    found = [None if named else seg.name(img, m) for m in masks]
                else:
                    masks, scores = seg.segment(img, prompt, SCORE_THR, MAX_INSTANCES)
            t3 = time.perf_counter()
            recs = seg.records(img, masks, scores, prompt)
            if spatial:
                recs = [{**r, "prompt": n or prompt} for r, n in zip(recs, found)]
            t4 = time.perf_counter()
            jpg, png = seg.render(img, masks, recs)
            images = base64.b64encode(jpg).decode(), base64.b64encode(png).decode()
            t5 = time.perf_counter()
            stored = [{**r, "segmentation": seg.rle(m)} for r, m in zip(recs, masks)]
            ms = lambda a, b: round((b - a) * 1000, 1)
            body = {
                **blank(), "request_id": request_id, "method": method, "config": seg.CONFIG[0], "model_version": seg.CONFIG[1],
                "prompt": prompt, "image_width": img.width, "image_height": img.height,
                "score_thr": 0.0 if spatial else SCORE_THR, "dedup_mask_iou": 0.0 if spatial else seg.DEDUP_MASK_IOU, "instances": recs,
                "annotated_jpg_b64": images[0], "label_png_b64": images[1],
                "timings_ms": {"decode": ms(t0, t1), "inference": ms(t2, t3), "postprocess": ms(t3, t4), "encode": ms(t4, t5), "total": ms(t0, t5)},
                "capture": capture,
            }  # fmt: skip

        # every request is kept: this is the source for cached replay
        folder.mkdir(parents=True)
        (folder / f"request.{kind}").write_bytes(raw)
        if spatial:
            (folder / "segmentation_prompt.json").write_text(json.dumps(spatial))
        (folder / "response.json").write_text(json.dumps(body))
        if stored is not None:
            (folder / "records.json").write_text(json.dumps(stored))
        return body

    from server.live import add_tracking

    add_tracking(app, gpu, mock, EXAMPLE)

    @app.post("/v1/detect")
    def detect(images: list[UploadFile] = File(...), prompt: str = Form(...), score_thr: float = Form(0.1)):
        """SAM 3 text detections on several images at once, as qwen3d_turbo/tools/sam_guided_grounding.py runs them (every
        detection above score_thr, no de-duplication, no cap), for 3D grounding over a walk
        (qwen3d_turbo/tools/live_ask.py). Per image: its size, the scores and the masks (np.packbits of the bool mask, row-major,
        image size, base64). Nothing is stored."""
        import numpy as np

        prompt = clean(prompt)
        if not 1 <= len(prompt) <= 64:
            raise ApiError(400, "BAD_REQUEST", "prompt must be 1 to 64 characters")
        if not 0 <= score_thr < 1:
            raise ApiError(400, "BAD_REQUEST", "score_thr must be in [0, 1)")
        out = []
        for upload in images:
            try:
                img = Image.open(io.BytesIO(upload.file.read(MAX_UPLOAD_BYTES + 1))).convert("RGB")
            except Exception:
                raise ApiError(400, "BAD_IMAGE", "every image must be a JPEG or PNG") from None
            if max(img.size) > MAX_SIDE:
                raise ApiError(400, "BAD_IMAGE", f"images must be at most {MAX_SIDE} px per side")
            scores, masks = [], []
            if not mock:
                seg = app.state.seg
                with gpu:
                    found, found_scores = seg._sam3(img, prompt, score_thr)
                    keep = found_scores > score_thr
                    found, found_scores = found[keep].cpu().numpy(), found_scores[keep].cpu().numpy()
                scores = [round(float(x), 4) for x in found_scores]
                masks = [base64.b64encode(np.packbits(m.astype(bool), axis=None)).decode() for m in found]
            out.append({"width": img.width, "height": img.height, "scores": scores, "masks": masks})
        return {"prompt": prompt, "score_thr": score_thr, "images": out}

    @app.get("/v1/results/{request_id}")
    def result(request_id: str):
        if not REQUEST_ID.fullmatch(request_id) or not (app.state.results / request_id / "response.json").is_file():
            raise ApiError(404, "NOT_FOUND", "unknown request_id")
        return {**json.loads((app.state.results / request_id / "response.json").read_text()), "cached": True}

    return app


app = create_app()
