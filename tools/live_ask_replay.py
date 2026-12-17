"""Replay a JPEG-mode SceneRecorder recording to the live ask server as the headset streams it, then ask questions:
tests qwen3d_turbo/tools/live_ask.py without the headset.

    python tools/live_ask_replay.py <recording dir> --url http://127.0.0.1:8001 [--every 12] [--until 0.5] \
        --ask "What objects are on the desk?" --ask "show me the monitor"

Frames: every --every-th recorded frame (the app sends about 2.5 per second; the JPEG recordings hold ~10-15 per second).
Depth: before each frame, every snapshot that arrived up to that frame's grab time. --until stops the walk early (a
share of the frames), as if asked mid-walk. Prints each answer's JSON without the points.
"""
import argparse
import json
import time
import uuid
import urllib.request
from pathlib import Path


def post(url, fields, files=()):
    boundary = uuid.uuid4().hex
    body = b''
    for k, v in fields.items():
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    for k, name, data in files:
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"; filename="{name}"\r\n'
                 f'Content-Type: application/octet-stream\r\n\r\n').encode() + data + b'\r\n'
    body += f'--{boundary}--\r\n'.encode()
    req = urllib.request.Request(url, body, {'Content-Type': f'multipart/form-data; boundary={boundary}'})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recording', type=Path)
    ap.add_argument('--url', default='http://127.0.0.1:8001')
    ap.add_argument('--every', type=int, default=12)
    ap.add_argument('--until', type=float, default=1.0)
    ap.add_argument('--ask', action='append', default=[])
    ap.add_argument('--realtime', action='store_true', help='stream at the recording\'s own pace')
    args = ap.parse_args()
    rec = args.recording
    frames = sorted(map(json.loads, (rec / 'frames.jsonl').read_text().splitlines()), key=lambda r: r['index'])
    depth = sorted(map(json.loads, (rec / 'depth.jsonl').read_text().splitlines()), key=lambda r: r['arrived_monotonic'])
    frames = frames[: max(1, int(len(frames) * args.until))][::args.every]
    post(args.url + '/v1/live/reset', {})
    d = 0
    t0, w0 = time.perf_counter(), frames[0]['grabbed_monotonic']
    for f in frames:
        if args.realtime:
            time.sleep(max(0.0, f['grabbed_monotonic'] - w0 - (time.perf_counter() - t0)))
        while d < len(depth) and depth[d]['arrived_monotonic'] <= f['grabbed_monotonic']:
            r = post(args.url + '/v1/live/depth', {'meta': json.dumps(depth[d])}, [('depth', 'd.bin', (rec / depth[d]['depth']).read_bytes())])
            d += 1
        r = post(args.url + '/v1/live/frame', {'meta': json.dumps(f)}, [('image', 'f.jpg', (rec / f['rgb']).read_bytes())])
    print('streamed', r, d, 'depth', flush=True)
    for q in args.ask:
        res = post(args.url + '/v1/live/ask', {'question': q})
        n = len(res.pop('points'))
        print(json.dumps(res | {'n_points': n}), flush=True)


if __name__ == '__main__':
    main()
