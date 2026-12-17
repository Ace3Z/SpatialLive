"""Live tracking over a WebSocket: follow instances of a /v1/segment answer through the frames a headset streams.

    ws://HOST:8000/v1/track

1. The client sends one text message: {"request_id": "...", "instance_ids": [3]}. The tracker starts on the image of that
   request with the masks of those instances, so the IDs are the instance_id values of that answer.
   The server answers {"type": "started", "request_id", "ids", "image_width", "image_height"}.
2. Then each frame is one binary message: the frame number as 4 bytes little-endian, then a JPEG of the request image's
   size, or smaller by a whole factor (1/2, 1/4, ...) to save encoding and bandwidth on the headset. A smaller frame is
   scaled up for the tracker, and its answer (label PNG, area_px, bbox_xywh) comes back at the size of the frame sent. The server answers each in order with {"type": "frame", "frame", "objects", "label_png_b64", "timings_ms"}:
   per ID present, score, area_px and bbox_xywh, and a label PNG as in /v1/segment (pixel value = instance_id, 0 = none),
   holding only the IDs that are present.
3. Any fault answers {"type": "error", "error_code", "error_message"} and closes the socket.

Objects can join and leave a running session (several objects followed at once, up to MAX_TRACKED), by text messages
between frames:
- {"type": "add", "request_id", "instance_id", "id"}: follow instance `instance_id` of another /v1/segment answer as
  `id` (1 to 255, the client's choice; an `id` already followed is replaced). The tracker starts again on that answer's
  image: the new object from its mask, and each object already followed from the mask the running tracker gives it on
  that image (one more step, on the answer's image, so the objects are followed onto it through the head's motion
  since the newest frame). Answer: {"type": "added", "id", "ids", "dropped"}; `dropped` are the objects the tracker did not see on that
  image, which cannot be carried over. The start forgets the tracker's memory of every object.
- {"type": "remove", "id"}: stop following `id`. It is only no longer answered for: the tracker goes on as it was, so
  the others keep their memory (until the next add starts again without it). Answer: {"type": "removed", "id", "ids",
  "dropped": []}. With none left, frames are answered with no objects.
`ids` are the objects followed from then on. A refused add or remove answers {"type": "add_failed" or "remove_failed",
"id", "error_code", "error_message"} and the session goes on.

One session at a time, as there is one tracker: a new session ends the one before with error_code TAKEN_OVER. The client
decides how many frames are in flight; the tracker reads every frame it is sent, in order (skipping frames costs
accuracy). The model is loaded on the first session, not at server start. The tracker is the EdgeTAM tracker of the
pipeline, qwen3d_turbo/tools/track_edgetam.py.

To check the masks by eye, set LIVE_DUMP_EVERY=N: every Nth frame is saved with its masks drawn on it, as
results/<request_id>/live/<frame>.jpg.
"""

import asyncio
import base64
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

MAX_TRACKED = 3  # real time holds up to 3 objects on one GPU
TOOLS = Path(__file__).resolve().parents[1] / "qwen3d_turbo" / "tools"
MAX_FRAME_BYTES = 8 * 2**20
HEADER = struct.Struct("<I")
DUMP_EVERY = int(os.environ.get("LIVE_DUMP_EVERY", "0"))


class SessionError(Exception):
    def __init__(self, code, message):
        self.code, self.message = code, message


class EchoTracker:
    """The mock's stand-in: every frame answers with the masks it started with, all present."""

    def start(self, frame, masks):
        self.masks = masks

    def step(self, frame):
        return {i: SimpleNamespace(mask=m, score=10.0, present=True) for i, m in self.masks.items()}


class Refused(Exception):
    """An add or remove that is refused; the session goes on."""

    def __init__(self, code, message):
        self.code, self.message = code, message


class Session:
    """One client's tracking: its tracker, the image size it tracks at, and the objects answered for."""

    def __init__(self, owner, model, size, dump_folder, masks):
        self.owner, self.model, self.size, self.dump_folder = owner, model, size, dump_folder
        self.started(masks)

    def started(self, masks):
        self.ids = sorted(masks)  # answered for; the tracker may hold removed ones too, until it starts again


def start_masks(folder, ids, mock, example):
    """{id: bool H x W} of the instances `ids` of a stored request, and its image as RGB."""
    image = next((p for p in (folder / "request.jpg", folder / "request.png") if p.is_file()), None)
    if image is None:
        raise SessionError("NOT_FOUND", "unknown request_id")
    rgb = cv2.cvtColor(cv2.imread(str(image), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if mock:
        # The mock answers every request with the chair example, so its masks come from the example's label PNG.
        png = base64.b64decode(json.loads(example.read_text())["label_png_b64"])
        label = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        masks = {i: label == i for i in ids if (label == i).any()}
        rgb = cv2.resize(rgb, (label.shape[1], label.shape[0]))
    else:
        from pycocotools import mask as mask_util

        records = json.loads((folder / "records.json").read_text())
        found = {r["instance_id"]: r["segmentation"] for r in records}
        masks = {i: mask_util.decode({**found[i], "counts": found[i]["counts"].encode("ascii")}).astype(bool) for i in ids if i in found}
    missing = [i for i in ids if i not in masks]
    if missing:
        raise SessionError("BAD_REQUEST", f"request has no instance {', '.join(map(str, missing))}")
    return rgb, masks


def answer(frame_number, tracks, timings, size):
    label = np.zeros((size[1], size[0]), np.uint8) if not tracks else None
    objects = []
    for i, t in sorted(tracks.items()):
        ys, xs = np.nonzero(t.mask) if t.present else ((), ())
        bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)] if len(xs) else [0, 0, 0, 0]
        objects.append({"id": int(i), "present": bool(t.present and len(xs)), "score": round(float(t.score), 3), "area_px": int(len(xs)), "bbox_xywh": bbox})
        if label is None:
            label = np.zeros(t.mask.shape, np.uint8)
        if len(xs):
            label[t.mask] = i
    t0 = time.perf_counter()
    png = cv2.imencode(".png", label, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
    timings["encode"] = round((time.perf_counter() - t0) * 1000, 1)
    return {"type": "frame", "frame": frame_number, "objects": objects, "label_png_b64": base64.b64encode(png).decode(), "timings_ms": timings}


def dump(folder, number, bgr, tracks):
    """The frame as sent, each mask tinted green with its outline in red."""
    out = bgr.copy()
    for t in tracks.values():
        if not t.present:
            continue
        m = t.mask.astype(np.uint8)
        out[t.mask] = (0.5 * out[t.mask] + (0, 127, 0)).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 0, 255), 1)
    folder.mkdir(exist_ok=True)
    cv2.imwrite(str(folder / f"{number:06d}.jpg"), out)


def add_tracking(app, gpu, mock, example):
    """Add ws /v1/track to the app. `gpu` is the lock /v1/segment holds, so the two never share the GPU at once."""
    state = {"tracker": None, "owner": None, "stepped": 0.0}
    loading = threading.Lock()

    def tracker():
        with loading:
            if state["tracker"] is None:
                if mock:
                    state["tracker"] = EchoTracker()
                else:
                    sys.path.insert(0, str(TOOLS))
                    from track_edgetam import Tracker  # torch and EdgeTAM only for the real server

                    with gpu:
                        state["tracker"] = Tracker()
            return state["tracker"]

    def begin(owner, request):
        ids = request.get("instance_ids") if isinstance(request, dict) else None
        request_id = request.get("request_id") if isinstance(request, dict) else None
        from server.app import REQUEST_ID  # noqa: the app module imports this one

        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            raise SessionError("BAD_REQUEST", "request_id must be the request_id of a /v1/segment answer")
        if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_TRACKED or not all(valid_id(i) for i in ids) or len(set(ids)) != len(ids):
            raise SessionError("BAD_REQUEST", f"instance_ids must be 1 to {MAX_TRACKED} different instance_id values")
        rgb, masks = start_masks(app.state.results / request_id, ids, mock, example)
        model = tracker()
        with gpu:
            state["owner"] = owner
            model.start(rgb, masks)
        return Session(owner, model, (rgb.shape[1], rgb.shape[0]), app.state.results / request_id / "live", masks)

    def valid_id(value):
        return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 255

    def add(session, message):
        """Follow one more object (or replace one), starting the tracker again on its answer's image."""
        from server.app import REQUEST_ID  # noqa: the app module imports this one

        new, request_id, instance_id = message.get("id"), message.get("request_id"), message.get("instance_id")
        if not valid_id(new) or not valid_id(instance_id):
            raise Refused("BAD_REQUEST", "id and instance_id must be whole numbers from 1 to 255")
        if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
            raise Refused("BAD_REQUEST", "request_id must be the request_id of a /v1/segment answer")
        if new not in session.ids and len(session.ids) >= MAX_TRACKED:
            raise Refused("FULL", f"already following {MAX_TRACKED} objects: remove one first")
        try:
            rgb, masks = start_masks(app.state.results / request_id, [instance_id], mock, example)
        except SessionError as e:
            raise Refused(e.code, e.message) from None
        width, height = session.size
        if (rgb.shape[1], rgb.shape[0]) != (width, height):
            raise Refused("BAD_REQUEST", f"the answer's image is {rgb.shape[1]} x {rgb.shape[0]}, the session's {width} x {height}")
        others = [i for i in session.ids if i != new]
        with gpu:
            if state["owner"] is not session.owner:
                raise SessionError("TAKEN_OVER", "a newer tracking session took the tracker")
            # The others where the running tracker sees them on this image; one it does not see is not carried.
            seen = session.model.step(rgb) if others else {}
            start = {i: seen[i].mask for i in others if i in seen and seen[i].present and seen[i].mask.any()}
            start[new] = masks[instance_id]
            session.model.start(rgb, start)
        before = session.ids
        session.started(start)
        return {"type": "added", "id": new, "ids": session.ids, "dropped": [i for i in before if i != new and i not in start]}

    def remove(session, message):
        """Stop answering for one object. The tracker goes on unchanged, so the others keep their memory."""
        gone = message.get("id")
        if gone not in session.ids:
            raise Refused("NOT_FOUND", "that id is not followed")
        session.ids = [i for i in session.ids if i != gone]
        return {"type": "removed", "id": gone, "ids": session.ids, "dropped": []}

    def control(session, message):
        kind = message.get("type") if isinstance(message, dict) else None
        if kind not in ("add", "remove"):
            raise SessionError("BAD_REQUEST", 'text messages after the start are {"type": "add", ...} or {"type": "remove", ...}')
        try:
            return (add if kind == "add" else remove)(session, message)
        except Refused as e:
            return {"type": kind + "_failed", "id": message.get("id"), "error_code": e.code, "error_message": e.message}

    def step(session, data):
        owner, model, size, dump_folder = session.owner, session.model, session.size, session.dump_folder
        t0 = time.perf_counter()
        if len(data) < HEADER.size + 2 or len(data) > MAX_FRAME_BYTES:
            raise SessionError("BAD_IMAGE", "a frame is 4 bytes of frame number and a JPEG of at most 8 MB")
        (number,) = HEADER.unpack_from(data)
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8, offset=HEADER.size), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SessionError("BAD_IMAGE", "the frame is not a JPEG")
        sent = bgr
        w, h = bgr.shape[1], bgr.shape[0]
        scaled = (w, h) != size
        if scaled:
            if size[0] % w or size[1] % h or size[0] // w != size[1] // h:
                raise SessionError("BAD_IMAGE", f"frames must be {size[0]} x {size[1]}, the size of the request image, or that divided by a whole number")
            bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        with gpu:
            if state["owner"] is not owner:
                raise SessionError("TAKEN_OVER", "a newer tracking session took the tracker")
            t2 = time.perf_counter()
            tracks = model.step(rgb) if session.ids else {}  # with no objects left, nothing to track
            tracks = {i: t for i, t in tracks.items() if i in session.ids}  # removed ones are not answered for
        t3 = time.perf_counter()
        if session.ids:
            state["stepped"] = time.monotonic()
        if scaled:
            small = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            tracks = {i: SimpleNamespace(mask=small(t.mask), score=t.score, present=t.present) for i, t in tracks.items()}
        ms = lambda a, b: round((b - a) * 1000, 1)
        if DUMP_EVERY and number % DUMP_EVERY == 0:
            dump(dump_folder, number, sent, tracks)
        body = answer(number, tracks, {"decode": ms(t0, t1), "track": ms(t2, t3), "encode": 0.0}, (w, h))
        body["timings_ms"]["total"] = ms(t0, time.perf_counter())
        return body

    @app.get("/v1/track/active")
    def track_active():
        """Whether live tracking is running (a frame tracked in the last 2 s), so other GPU work on this machine (the
        live ask server's background scene preparation) can hold back while it is."""
        return {"active": time.monotonic() - state["stepped"] < 2.0}

    @app.websocket("/v1/track")
    async def track(websocket: WebSocket):
        await websocket.accept()
        owner = object()
        try:
            try:
                request = json.loads(await websocket.receive_text())
            except (ValueError, KeyError):
                raise SessionError("BAD_REQUEST", 'the first message must be JSON text: {"request_id": ..., "instance_ids": [...]}') from None
            session = await asyncio.to_thread(begin, owner, request)
            width, height = session.size
            await websocket.send_json({"type": "started", "request_id": request["request_id"], "ids": session.ids, "image_width": width, "image_height": height})
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if message.get("bytes") is not None:
                    await websocket.send_json(await asyncio.to_thread(step, session, message["bytes"]))
                    continue
                try:
                    control_message = json.loads(message.get("text") or "")
                except ValueError:
                    raise SessionError("BAD_REQUEST", "a text message must be JSON") from None
                await websocket.send_json(await asyncio.to_thread(control, session, control_message))
        except WebSocketDisconnect:
            return
        except SessionError as e:
            await websocket.send_json({"type": "error", "error_code": e.code, "error_message": e.message})
            await websocket.close(code=1008)
        except Exception as e:  # model fault
            await websocket.send_json({"type": "error", "error_code": "SERVER_ERROR", "error_message": f"{type(e).__name__}: {e}"})
            await websocket.close(code=1011)
