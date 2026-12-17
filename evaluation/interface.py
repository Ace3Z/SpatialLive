"""The interface: check the HTTP API of the segmentation server the way a client such as the Quest app meets it.

    python -m evaluation.interface check DATA_DIR OUT_DIR URL STAND_IN_URL

It sends real frames (SUN RGB-D and COCO, every method, JPEG and PNG uploads), requests at the documented limits,
every refusal and 8 parallel clients to the server at URL, and all but the parallel requests to its stand-in
(uvicorn server.mock:app). Every answered request is also fetched again from /v1/results. It writes OUT_DIR/report.json,
OUT_DIR/classes.cs and one line per request in OUT_DIR/answers_server.jsonl and OUT_DIR/answers_stand_in.jsonl.
The contract is the API of server/app.py.
"""

import base64
import io
import json
import random
import sys
import time
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image

from server.app import REQUEST_ID, blank, clean

IMAGE = (Path(__file__).resolve().parents[1] / "unity/Assets/Resources/Capture/Chair/request.bytes").read_bytes()  # the Quest app's chair frame (JPEG)
COLORS = {"black", "blue", "brown", "grey", "green", "orange", "pink", "purple", "red", "white", "yellow"}
RECORD_KEYS = {"instance_id", "prompt", "score", "bbox_xywh", "area_px", "anchor_px", "anchor_radius_px", "samples_px", "color", "color_top2", "color_rgb"}  # fmt: skip


def unity_safe(v):
    """Unity's JsonUtility cannot parse nulls or arrays of arrays."""
    if isinstance(v, dict):
        return all(unity_safe(x) for x in v.values())
    if isinstance(v, list):
        return all(not isinstance(x, list) and unity_safe(x) for x in v)
    return v is not None


def check_shape(t, body):
    t.assertEqual(set(body), set(blank()))
    t.assertEqual(set(body["timings_ms"]), set(blank()["timings_ms"]))
    t.assertTrue(unity_safe(body))


def check_response(t, body):
    """The contract of server/app.py, checked on a successful answer of any server."""
    check_shape(t, body)
    t.assertEqual(body["error_code"], "")
    t.assertRegex(body["request_id"], REQUEST_ID)
    w, h = body["image_width"], body["image_height"]
    label = Image.open(io.BytesIO(base64.b64decode(body["label_png_b64"])))
    t.assertEqual((label.mode, label.size), ("L", (w, h)))
    t.assertEqual(Image.open(io.BytesIO(base64.b64decode(body["annotated_jpg_b64"]))).size, (w, h))
    recs = body["instances"]
    t.assertEqual([r["instance_id"] for r in recs], list(range(1, len(recs) + 1)))
    t.assertEqual([r["score"] for r in recs], sorted((r["score"] for r in recs), reverse=True))
    t.assertLessEqual({value for _, value in label.getcolors()}, set(range(len(recs) + 1)))
    for r in recs:
        t.assertEqual(set(r), RECORD_KEYS)
        t.assertGreater(r["score"], body["score_thr"])
        x, y, bw, bh = r["bbox_xywh"]
        t.assertTrue(0 <= x and 0 <= y and bw > 0 and bh > 0 and x + bw <= w and y + bh <= h, r)
        t.assertLessEqual(r["area_px"], bw * bh)
        points = [r["anchor_px"]] + [r["samples_px"][i : i + 2] for i in range(0, len(r["samples_px"]), 2)]
        t.assertLessEqual(len(points), 9)
        for px, py in points:
            t.assertTrue(x <= px < x + bw and y <= py < y + bh, r)
            t.assertNotEqual(label.getpixel((px, py)), 0)  # inside a mask; a smaller overlapping instance may own the pixel
        t.assertLessEqual({r["color"], r["color_top2"]}, COLORS)
        t.assertTrue(len(r["color_rgb"]) == 3 and all(0 <= v <= 255 for v in r["color_rgb"]))

# The answers as classes for Unity's JsonUtility: the C# type of every field, in the order of the JSON
CLASSES = {
    "SegmentResponse": {
        "api_version": "string", "request_id": "string", "cached": "bool", "method": "string", "config": "string", "model_version": "string",
        "prompt": "string", "image_width": "int", "image_height": "int", "score_thr": "float", "dedup_mask_iou": "float",
        "instances": "Instance[]", "annotated_jpg_b64": "string", "label_png_b64": "string", "timings_ms": "Timings",
        "capture": "string", "error_code": "string", "error_message": "string",
    },
    "Instance": {
        "instance_id": "int", "prompt": "string", "score": "float", "bbox_xywh": "int[]", "area_px": "int", "anchor_px": "int[]",
        "anchor_radius_px": "float", "samples_px": "int[]", "color": "string", "color_top2": "string", "color_rgb": "int[]",
    },
    "Timings": {"decode": "float", "inference": "float", "postprocess": "float", "encode": "float", "total": "float"},
    "HealthResponse": {"api_version": "string", "ready": "bool", "default_method": "string", "methods": "string[]"},
}  # fmt: skip
DATASETS = {"sunrgbd": ("sunrgbd/gt_val.json", "sunrgbd"), "coco": ("coco/gt_val500.json", "coco/val2017")}  # ground truth, image folder
FRAMES = 30  # per dataset; every frame is sent once per method with a category labelled in it and with one that is not
UPLOADS = {"JPEG as stored": None, "RGB PNG": "RGB", "RGBA PNG": "RGBA"}  # what Unity's EncodeToJPG and EncodeToPNG write
CLIENTS, PER_CLIENT = 8, 25
MAX_SIDE, MAX_BYTES, MAX_PROMPT, MAX_CAPTURE = 4096, 20 * 2**20, 64, 2**20  # the limits in server/app.py
T = unittest.TestCase()  # check_response needs its assert methods


def csharp():
    """CLASSES as C# source."""
    fields = lambda cls: "\n".join(f"    public {kind} {name};" for name, kind in cls.items())
    return "using System;\n\n" + "\n\n".join(f"[Serializable]\npublic class {name}\n{{\n{fields(cls)}\n}}" for name, cls in CLASSES.items()) + "\n"


def mismatches(value, kind, path=None):
    """Where a parsed JSON value does not fit a C# type of CLASSES: missing, null, of another type, or not in the class."""
    path = path or kind
    if kind.endswith("[]"):
        if not isinstance(value, list):
            return [f"{path}: not an array"]
        return [m for i, v in enumerate(value) for m in mismatches(v, kind[:-2], f"{path}[{i}]")]
    if kind in CLASSES:
        if not isinstance(value, dict):
            return [f"{path}: not an object"]
        cls = CLASSES[kind]
        named = [f"{path}.{k}: missing" for k in cls if k not in value] + [f"{path}.{k}: not in the class" for k in value if k not in cls]
        return named + [m for k in cls if k in value for m in mismatches(value[k], cls[k], f"{path}.{k}")]
    # an integer literal fills a C# float, a number with a decimal point does not fill an int; bool is not a number
    fits = {"string": type(value) is str, "bool": type(value) is bool, "int": type(value) is int, "float": type(value) in (int, float)}[kind]
    return [] if fits else [f"{path}: {json.dumps(value)[:40]} is not {kind}"]


def declared(kind, path):
    """Every field under a C# type of CLASSES, as (path, C# type). An array element has the path of its array plus []."""
    yield path, kind
    if kind.endswith("[]"):
        yield from declared(kind[:-2], path + "[]")
    for name, inner in CLASSES.get(kind, {}).items():
        yield from declared(inner, f"{path}.{name}")


def count_types(value, path, seen):
    """Add the JSON type of a parsed value, and of everything inside it, to seen[path]."""
    name = {dict: "object", list: "array", str: "string", bool: "bool", int: "int", float: "float", type(None): "null"}[type(value)]
    seen.setdefault(path, Counter())[name] += 1
    for key, inner in value.items() if name == "object" else ():
        count_types(inner, f"{path}.{key}", seen)
    for inner in value if name == "array" else ():
        count_types(inner, path + "[]", seen)


def answers(rows):
    """Every answer in rows as (class, parsed body): the answer to each request and, where one was fetched, its replay."""
    return [(r["kind"], body) for r in rows for body in [r["body"]] + ([r["replay"]] if "replay" in r else [])]


def types(rows):
    """For every field: its C# type in CLASSES and how often each JSON type arrived for it."""
    seen = {}
    for kind, body in answers(rows):
        count_types(body, kind, seen)
    table = {path: {"csharp": kind, "json": dict(seen.pop(path, {}))} for root in ("SegmentResponse", "HealthResponse") for path, kind in declared(root, root)}
    return table | {path: {"csharp": "not in the classes", "json": dict(n)} for path, n in seen.items()}


def differing(a, b, ignore=()):
    """Names of the top-level fields in which two answers differ. Compared as JSON text: for Python true equals 1 and 1280 equals 1280.0."""
    text = lambda v: json.dumps(v, sort_keys=True)
    return sorted(k for k in a.keys() | b.keys() if k not in ignore and (k not in a or k not in b or text(a[k]) != text(b[k])))


def row(kind, case, response, body, checks, **more):
    """One answer and the checks it fails, each with the reason."""
    failed = {}
    for name, check in checks.items():
        try:
            check()
        except Exception as e:  # not only AssertionError: a check also stumbles over a missing field or a broken image
            failed[name] = f"{type(e).__name__}: {e}".splitlines()[0][:300]
    return {"kind": kind, "case": case, "status": response.status_code, "body": body, "checks": list(checks), "failed": failed, **more}


def parsed(response):
    try:
        return response.json()
    except ValueError:
        return None


def health(client):
    response = client.get("/v1/health")
    body = parsed(response)
    checks = {
        "status": lambda: T.assertEqual(response.status_code, 200),
        "types": lambda: T.assertEqual(mismatches(body, "HealthResponse"), []),
        "contract": lambda: T.assertEqual(body, {"api_version": "1.0", "ready": True, "default_method": "sam3", "methods": ["sam3"]}),
    }
    return row("HealthResponse", "GET /v1/health", response, body, checks)


def ask(client, case, image, prompt, method=None, capture=None):
    """One request that the server must answer, with instances or with none. Returns the answer, its replay and the checks they fail."""
    form = {k: v for k, v in (("prompt", prompt), ("method", method), ("capture", capture)) if v is not None}
    t0 = time.perf_counter()
    response = client.post("/v1/segment", files={"image": ("frame", image)}, data=form)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    body = parsed(response)
    want = {"prompt": clean(prompt), "method": (method or "").strip().lower() or "sam3", "capture": capture or ""}

    again = {}

    def replay():
        stored = client.get(f"/v1/results/{body['request_id']}")
        again["replay"] = parsed(stored)
        T.assertEqual((stored.status_code, differing(again["replay"], {**body, "cached": True})), (200, []))

    checks = {
        "status": lambda: T.assertEqual((response.status_code, body["cached"]), (200, False)),
        "types": lambda: T.assertEqual(mismatches(body, "SegmentResponse"), []),
        "contract": lambda: check_response(T, body),
        # the names of the fields that are not echoed, not the values: unittest takes minutes to describe how two long strings differ
        "echo": lambda: T.assertEqual([k for k in want if body[k] != want[k]] + [r["instance_id"] for r in body["instances"] if r["prompt"] != want["prompt"]], []),
        "size": lambda: T.assertEqual((body["image_width"], body["image_height"]), Image.open(io.BytesIO(image)).size),
        "replay": replay,
    }
    return row("SegmentResponse", case, response, body, checks, client_ms=ms, bytes=len(response.content)) | again


def refuse(client, case, status, code, method="POST", path="/v1/segment", **send):
    """One request that must be refused with this HTTP status and error_code, in the shape of every answer."""
    response = client.request(method, path, follow_redirects=False, **send)  # a redirect is an answer too
    body = parsed(response)
    checks = {
        "status": lambda: T.assertEqual((response.status_code, (body or {}).get("error_code")), (status, code)),
        "types": lambda: T.assertEqual(mismatches(body, "SegmentResponse"), []),
        "shape": lambda: T.assertEqual((bool(body["error_message"]), differing(body, blank(), ("error_code", "error_message"))), (True, [])),
    }
    return row("SegmentResponse", case, response, body, checks, expected=f"{status} {code}")


def frame_requests(data, methods):
    """(case, image bytes, prompt, method) for FRAMES evenly spaced labelled images of each dataset."""
    out = []
    for name, (gt_file, folder) in DATASETS.items():
        gt = json.loads((data / gt_file).read_text())
        names = {c["id"]: c["name"] for c in gt["categories"]}
        labelled = {}
        for a in gt["annotations"]:
            labelled.setdefault(a["image_id"], []).append(names[a["category_id"]])
        images = [im for im in gt["images"] if im["id"] in labelled]
        for i, im in enumerate(images[:: len(images) // FRAMES][:FRAMES]):
            upload = list(UPLOADS)[i % len(UPLOADS)]
            raw = (data / folder / im["file_name"]).read_bytes()
            if UPLOADS[upload]:
                png = io.BytesIO()
                Image.open(io.BytesIO(raw)).convert(UPLOADS[upload]).save(png, format="PNG")
                raw = png.getvalue()
            spell = (lambda s: f"  {s.upper()} ") if i % 2 else str  # the server strips and lowercases prompt and method
            absent = [n for n in names.values() if n not in labelled[im["id"]]]
            for method in methods:
                for what, prompt in (("labelled", labelled[im["id"]][0]), ("not labelled", absent[i % len(absent)])):
                    out.append((f"{name} {im['file_name']} | {upload} | {method} | {what}: {prompt}", raw, spell(prompt), spell(method)))
    return out


def limits(client, image, methods):
    """Requests at the limits server/app.py gives, which the server must still answer."""

    def encoded(img, **how):
        raw = io.BytesIO()
        img.save(raw, **how)
        return raw.getvalue()

    img = Image.open(io.BytesIO(image))
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: a viewer turns the picture by 90 degrees, the server must not
    widest = encoded(img.resize((MAX_SIDE, MAX_SIDE * img.height // img.width)), format="JPEG")
    middle = len(image) // 2
    return [
        ask(client, "no method part: sam3 answers", image, "chair"),
        ask(client, "empty method: sam3 answers", image, "chair", ""),
        ask(client, f"prompt of {MAX_PROMPT} characters", image, "chair " * 10 + "seat"),
        ask(client, "prompt with letters outside ASCII", image, "Stühle 椅子"),
        ask(client, "capture comes back unchanged", image, "chair", capture='{"pose": [0.1, 1.5, -2.0]}\nZürich "lab" 椅子'),
        ask(client, "capture of 1 MB", image, "chair", capture="x" * MAX_CAPTURE),
        ask(client, "JPEG with an EXIF rotation: the size as stored", encoded(img, format="JPEG", exif=exif), "chair"),
        ask(client, "JPEG padded to exactly 20 MB", image + bytes(MAX_BYTES - len(image)), "chair"),
        # a known limit, named in server/app.py: BAD_IMAGE only covers a file that cannot be decoded. This one can, as a garbled picture
        ask(client, "JPEG with 4,000 bytes in its middle set to zero: answered, not refused", image[:middle] + bytes(4000) + image[middle + 4000 :], "chair"),
    ] + [ask(client, f"image {MAX_SIDE} px wide | {method}", widest, "chair", method) for method in methods]


def errors(client, image):
    """Every refusal a client can run into, with the status and error_code that server/app.py gives for it."""
    gif, wide = io.BytesIO(), io.BytesIO()
    Image.new("RGB", (8, 8)).save(gif, format="GIF")
    Image.new("RGB", (MAX_SIDE + 1, 8)).save(wide, format="PNG")
    bad = lambda case, code, raw=image, **form: refuse(client, case, 400, code, files={"image": ("frame", raw)}, data=form)
    return [
        refuse(client, "no image part", 400, "BAD_REQUEST", files={"prompt": (None, "chair")}),
        bad("no prompt part", "BAD_REQUEST"),
        bad("prompt is empty", "BAD_REQUEST", prompt=""),
        bad("prompt is only spaces", "BAD_REQUEST", prompt="   "),
        bad(f"prompt of {MAX_PROMPT + 1} characters", "BAD_REQUEST", prompt="x" * (MAX_PROMPT + 1)),
        bad("unknown method", "BAD_REQUEST", prompt="chair", method="sam4"),
        bad("image is text", "BAD_IMAGE", b"not an image", prompt="chair"),
        bad("image is empty", "BAD_IMAGE", b"", prompt="chair"),
        bad("image is a GIF", "BAD_IMAGE", gif.getvalue(), prompt="chair"),
        bad("image is a JPEG cut in half", "BAD_IMAGE", image[: len(image) // 2], prompt="chair"),
        bad("image is a PNG cut in half", "BAD_IMAGE", wide.getvalue()[: len(wide.getvalue()) // 2], prompt="chair"),
        bad(f"image is {MAX_SIDE + 1} px wide", "BAD_IMAGE", wide.getvalue(), prompt="chair"),
        bad("image is 20 MB and one byte", "BAD_IMAGE", image + bytes(MAX_BYTES + 1 - len(image)), prompt="chair"),
        refuse(client, "unknown request id", 404, "NOT_FOUND", "GET", "/v1/results/20260101T000000Z-abcdef"),
        refuse(client, "request id of the wrong form", 404, "NOT_FOUND", "GET", "/v1/results/nope"),
        refuse(client, "unknown path", 404, "NOT_FOUND", "GET", "/v1/nothing"),
        refuse(client, "GET /v1/segment", 405, "BAD_REQUEST", "GET"),
        refuse(client, "POST /v1/health", 405, "BAD_REQUEST", "POST", "/v1/health"),
        refuse(client, "DELETE /v1/results/<id>", 405, "BAD_REQUEST", "DELETE", "/v1/results/20260101T000000Z-abcdef"),
        bad("capture of 1 MB and one byte", "BAD_REQUEST", prompt="chair", capture="x" * (MAX_CAPTURE + 1)),
        refuse(client, "body is JSON, not a multipart form", 400, "BAD_REQUEST", json={"prompt": "chair"}),
        refuse(client, "image part without a file name", 400, "BAD_REQUEST", files={"image": (None, image), "prompt": (None, "chair")}),
        refuse(client, "POST /v1/segment/ (unknown path: a slash too many)", 404, "NOT_FOUND", path="/v1/segment/", files={"image": ("frame", image)}, data={"prompt": "chair"}),
    ]


def parallel(client, requests, alone):
    """CLIENTS clients at once, each sending PER_CLIENT of the frame requests again. Every answer must equal the one the
    same request got when it was sent alone, and no request id may repeat."""
    per = min(PER_CLIENT, len(requests) // CLIENTS)  # SAM 3 alone gives half the frame requests two models gave
    picked = random.Random(0).sample(range(len(requests)), CLIENTS * per)
    shares = [picked[c * per : (c + 1) * per] for c in range(CLIENTS)]
    with ThreadPoolExecutor(CLIENTS) as pool:
        rows = [r for share in pool.map(lambda share: [ask(client, *requests[i]) for i in share], shares) for r in share]
    ids = Counter((r["body"] or {}).get("request_id") for r in alone + rows)
    for i, r in zip(picked, rows):
        r["checks"] += ["same as alone", "unique id"]
        a, b = r["body"] or {}, alone[i]["body"] or {}
        if differ := differing(a, b, ("request_id", "timings_ms")):
            inside = sorted({k for x, y in zip(a.get("instances", []), b.get("instances", [])) for k in differing(x, y)})
            r["failed"]["same as alone"] = "differs in " + ", ".join(differ) + (f" (of an instance: {', '.join(inside)})" if inside else "")
        if ids[a.get("request_id")] > 1:
            r["failed"]["unique id"] = "this request id was given twice"
    return rows


def check(client, data, with_parallel):
    """Everything check sends to one server, as rows by part."""
    methods = client.get("/v1/health").json()["methods"]
    requests = frame_requests(data, methods)
    parts = {"health": [health(client)], "frames": [ask(client, *r) for r in requests], "limits": limits(client, IMAGE, methods), "errors": errors(client, IMAGE)}
    if with_parallel:
        parts["parallel"] = parallel(client, requests, parts["frames"])
    return parts


def answer(r):
    """HTTP status and error_code of a row, such as "400 BAD_IMAGE" or "200"."""
    return f"{r['status']} {(r['body'] or {}).get('error_code', '')}".strip()


def summary(rows):
    """How many answers pass every check, how many pass each one, and every failure by case."""
    ran, failed = Counter(n for r in rows for n in r["checks"]), Counter(n for r in rows for n in r["failed"])
    return {
        "requests": len(rows),
        "passed": sum(not r["failed"] for r in rows),
        "passed_by_check": {n: f"{ran[n] - failed[n]} of {ran[n]}" for n in ran},
        "answers": dict(Counter(answer(r) for r in rows)),
        "without_instances": sum(r["status"] == 200 and (r["body"] or {}).get("instances") == [] for r in rows),
        "failed": {r["case"]: r["failed"] for r in rows if r["failed"]},
    }


def parity(a, b):
    """Where two servers answer the same requests differently: HTTP status, error_code, or the JSON types of a field."""
    other = {r["case"]: r for r in b}
    seen = [{path: sorted(t["json"]) for path, t in types(rows).items()} for rows in (a, b)]
    return {
        "requests": len(a),
        "different_answer": {r["case"]: [answer(r), answer(other[r["case"]])] for r in a if answer(r) != answer(other[r["case"]])},
        "different_types": {path: [s.get(path, []) for s in seen] for path in sorted(seen[0].keys() | seen[1].keys()) if seen[0].get(path) != seen[1].get(path)},
    }


def shortened(body):
    """An answer with its long strings (the two images) cut, for the answers file."""
    if not isinstance(body, dict):
        return body
    return {k: f"{v[:60]}... ({len(v)} characters)" if isinstance(v, str) and len(v) > 200 else v for k, v in body.items()}


def report(parts):
    """What check writes to report.json, from the rows of the server and of its stand-in: parts[name][part] is a list of rows."""
    out, shared = {}, {}
    for name, by_part in parts.items():
        every = [r for rows in by_part.values() for r in rows]
        shared[name] = [r for part, rows in by_part.items() if part != "parallel" for r in rows]
        out[name] = {
            **{part: summary(rows) for part, rows in by_part.items()},
            "answers_checked": len(answers(every)),
            "answers_that_do_not_fit_the_classes": sum(bool(mismatches(body, kind)) for kind, body in answers(every)),
            "types": types(every),
        }
    out["refusals"] = [
        {"case": a["case"], "documented": a["expected"], "server": answer(a), "stand_in": answer(b), "error_message": (a["body"] or {}).get("error_message", "")}
        for a, b in zip(shared["server"], shared["stand_in"]) if "expected" in a
    ]  # fmt: skip
    out["parity"] = parity(shared["server"], shared["stand_in"])
    out["csharp_classes"] = csharp()
    return out


if __name__ == "__main__":
    data, out, urls = Path(sys.argv[2]), Path(sys.argv[3]), {"server": sys.argv[4], "stand_in": sys.argv[5]}
    out.mkdir(parents=True, exist_ok=True)
    parts = {}
    for name, url in urls.items():
        with httpx.Client(base_url=url, timeout=300) as client:
            parts[name] = check(client, data, with_parallel=name == "server")
        with (out / f"answers_{name}.jsonl").open("w") as f:
            for part, rows in parts[name].items():
                for r in rows:
                    f.write(json.dumps({"part": part, **r} | {k: shortened(r[k]) for k in ("body", "replay") if k in r}) + "\n")
    result = {"urls": urls, **report(parts)}
    (out / "report.json").write_text(json.dumps(result, indent=1))
    (out / "classes.cs").write_text(csharp())
    for name in urls:
        for part, rows in parts[name].items():
            print(f"{name} {part}: {result[name][part]['passed']} of {len(rows)} requests pass every check")
            for check_name in dict.fromkeys(n for r in rows for n in r["failed"]):
                fails = [r for r in rows if check_name in r["failed"]]
                print(f"    {len(fails)} fail '{check_name}', for example {fails[0]['case']}: {fails[0]['failed'][check_name]}")
        print(f"{name}: {result[name]['answers_that_do_not_fit_the_classes']} of {result[name]['answers_checked']} answers (replays counted) do not fit the C# classes")
    print(f"stand-in against server: {len(result['parity']['different_answer'])} of {result['parity']['requests']} requests answered with another status or error_code, {len(result['parity']['different_types'])} fields with other JSON types")
