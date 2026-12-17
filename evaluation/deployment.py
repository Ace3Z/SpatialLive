"""The deployment method: how long one request takes, per model and per stage of the server.

    python -m evaluation.deployment frames GT_JSON IMAGE_DIR FRAMES_DIR
    python -m evaluation.deployment time FRAMES_DIR OUT_DIR URL

time sends every frame in FRAMES_DIR (JPEG or PNG) with every prompt in FRAMES_DIR/prompts.txt (one per line) to each
model of the server at URL, one request after the other. Per model: 10 warm-up requests that are not counted, then every
pair ordered by prompt, so that the prompt is the one of the request before, then every pair ordered by frame, so that
the prompt is new on every request. It writes OUT_DIR/requests.jsonl (one line per request) and OUT_DIR/latency.json,
and prints median, 95th percentile and maximum of every stage in timings_ms, of the total and of the time the client
waited, for all answers and for those with an instance (properties and pictures cost time per instance). Run it where
the client runs: on the server for the server's own times, at the laptop end of the SSH tunnel for
what a client waits. Nobody else may use the server meanwhile: "waiting for the GPU" must stay near zero.
The warm-up hides what the first request after a pause costs; it is the first line of requests.jsonl.
frames builds the stand-in for real captures: 20 evenly spaced images of a COCO-format ground truth, resized to
1280 x 960 like a Quest 3 capture, the chair example, and the category names as prompts.txt.
"""

import json
import statistics
import sys
import time
from pathlib import Path

import httpx
from PIL import Image

CHAIR = Path(__file__).resolve().parents[1] / "unity/Assets/Resources/Capture/Chair/request.bytes"  # the chair frame (JPEG) of the Quest app
FRAMES = 20
SIZE = (1280, 960)
WARM_UP = 10
SAME, NEW = "same prompt as the request before", "new prompt"
ALL, FOUND = "all answers", "answers with an instance"
STAGES = ("decode", "inference", "postprocess", "encode")  # the parts of timings_ms, in the order they happen
WAIT = "waiting for the GPU"  # the rest of total: another request held the GPU
MS = (*STAGES, WAIT, "total", "client")


def frames(gt_json, image_dir, out):
    """Write the stand-in frames, the chair example and prompts.txt to the folder out."""
    gt = json.loads(Path(gt_json).read_text())
    out.mkdir(parents=True, exist_ok=True)
    for im in gt["images"][:: max(1, len(gt["images"]) // FRAMES)][:FRAMES]:
        Image.open(Path(image_dir) / im["file_name"]).convert("RGB").resize(SIZE).save(out / f"{im['id']}.jpg", quality=90)
    (out / "chair.jpg").write_bytes(CHAIR.read_bytes())
    (out / "prompts.txt").write_text("".join(c["name"] + "\n" for c in gt["categories"]))


def plan(frames, prompts):
    """The requests to one model in the order they are sent, as (frame, prompt, kind): "warm-up", SAME or NEW."""
    by_prompt = [(f, p) for p in prompts for f in frames]
    by_frame = [(f, p) for f in frames for p in prompts]
    warm = [(frames[i % len(frames)], prompts[0]) for i in range(WARM_UP)]
    order = warm + by_prompt + by_frame
    return [(f, p, "warm-up" if i < WARM_UP else SAME if p == order[i - 1][1] else NEW) for i, (f, p) in enumerate(order)]


def ask(client, name, image, prompt, method):
    """One request: the times the server reports and the time the client waited for the whole answer, in ms."""
    t0 = time.perf_counter()
    response = client.post("/v1/segment", files={"image": (name, image)}, data={"prompt": prompt, "method": method})
    client_ms = (time.perf_counter() - t0) * 1000
    if response.status_code != 200:
        raise RuntimeError(f"{method}, {name}, {prompt!r}: HTTP {response.status_code} {response.text[-200:]}")
    body = response.json()
    ms = body["timings_ms"]
    return {
        "config": body["config"], "frame": name, "size": f"{body['image_width']} x {body['image_height']}", "prompt": prompt,
        "request_id": body["request_id"], "instances": len(body["instances"]), "answer_bytes": len(response.content),
        **ms, WAIT: round(ms["total"] - sum(ms[s] for s in STAGES), 1) + 0.0, "client": round(client_ms, 1),  # + 0.0: no "-0.0"
    }  # fmt: skip


def measure(client, frames_dir):
    """Every request of plan() to every model of the server. One row per request, warm-up included."""
    images = {f.name: f.read_bytes() for f in sorted(Path(frames_dir).iterdir()) if f.suffix.lower() in (".jpg", ".jpeg", ".png")}
    prompts = [p for p in (Path(frames_dir) / "prompts.txt").read_text().splitlines() if p.strip()]
    methods = client.get("/v1/health").json()["methods"]
    requests = plan(list(images), prompts)
    return [{"kind": kind, **ask(client, name, images[name], prompt, method)} for method in methods for name, prompt, kind in requests]


def spread(values):
    """Median, 95th percentile (interpolated between the sorted values) and maximum."""
    p95 = statistics.quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0]
    return {"median": round(statistics.median(values), 1), "p95": round(p95, 1), "max": round(max(values), 1)}


def summary(rows):
    """Per model, kind of request and kind of answer, without the warm-up: how many, mean instances, and every time in MS."""
    groups = []
    for config in dict.fromkeys(r["config"] for r in rows):
        for kind in (SAME, NEW):
            for answers, least in ((ALL, 0), (FOUND, 1)):
                g = [r for r in rows if (r["config"], r["kind"]) == (config, kind) and r["instances"] >= least]
                if g:
                    groups.append({
                        "config": config, "kind": kind, "answers": answers, "requests": len(g), "frame_sizes": sorted({r["size"] for r in g}),
                        "instances_mean": round(statistics.mean(r["instances"] for r in g), 2),
                        "answer_bytes_median": statistics.median(r["answer_bytes"] for r in g),
                        "ms": {name: spread([r[name] for r in g]) for name in MS},
                    })  # fmt: skip
    return groups


def table(groups):
    """The summary as text."""
    lines = []
    for g in groups:
        lines.append(
            f"{g['config']}, {g['kind']}, {g['answers']}: {g['requests']} requests, frames {', '.join(g['frame_sizes'])}, "
            f"{g['instances_mean']} instances per request, answer {g['answer_bytes_median'] / 1000:.0f} kB"
        )
        lines.append(f"    {'ms':<22}{'median':>8}{'p95':>8}{'max':>8}")
        lines += [f"    {name:<22}{v['median']:>8}{v['p95']:>8}{v['max']:>8}" for name, v in g["ms"].items()]
    return "\n".join(lines)


def run(frames_dir, out, url):
    """Measure the server at url, write requests.jsonl and latency.json to the folder out, and return the table."""
    with httpx.Client(base_url=url, timeout=300) as client:
        rows = measure(client, frames_dir)
    groups = summary(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "latency.json").write_text(json.dumps({"url": url, "warm_up_requests_per_model": WARM_UP, "groups": groups}, indent=1))
    return table(groups)


if __name__ == "__main__":
    if sys.argv[1] == "frames":
        frames(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        print(run(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]))
