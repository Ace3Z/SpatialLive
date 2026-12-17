"""Overlay video (H.264 mp4) of an EdgeTAM track: masks.jsonl of tools/track_mask.py or tools/online_chain.py drawn on
the frames of an exported Quest sequence (tools/quest/export_sequence.py).

    python tools/quest/track_video.py --masks outputs/quest_cvprw/chain/office_desk_01/9/masks.jsonl \
        --sequence outputs/quest_cvprw/seq/office_desk_01/office_desk_01 --title "the keyboard" --out keyboard.mp4 \
        [--width 640] [--crf 28] [--max-mb 10]

Any env with OpenCV and pycocotools (the SAM env). The mask is tinted orange with its outline; the label gives the query,
the frame and the tracker's state (start mask, tracked with its object score, or absent). Encoded with ffmpeg libx264
(yuv420p, 30 fps); if the file is larger than --max-mb it is encoded again with a higher CRF.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_util

TINT = np.array([0, 140, 255])  # BGR orange


def frame_bgr(sequence, k, width):
    img = cv2.imread(str(sequence / "results" / f"frame{k:06d}.jpg"))
    h = int(round(img.shape[0] * width / img.shape[1] / 2)) * 2
    return cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)


def render(records, sequence, title, width):
    for r in records:
        img = frame_bgr(sequence, r["frame"], width)
        m = mask_util.decode(r["rle"]).astype(bool)
        m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        img[m] = (img[m] * 0.45 + TINT * 0.55).astype(np.uint8)
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 200, 255), 2)
        state = "start mask" if r["score"] is None else (f"tracked, score {r['score']:.1f}" if r["present"] else "absent")
        text = [f"\"{title}\"", f"frame {r['frame']}  {state}"]
        for i, t in enumerate(text):
            for colour, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(img, t, (10, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, thick, cv2.LINE_AA)
        yield img


def encode(frames, out, crf, fps=30):
    proc = None
    for img in frames:
        if proc is None:
            h, w = img.shape[:2]
            proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                     "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, f"ffmpeg failed for {out}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", type=Path, required=True)
    ap.add_argument("--sequence", type=Path, required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--crf", type=int, default=28)
    ap.add_argument("--max-mb", type=float, default=10)
    args = ap.parse_args()
    records = [json.loads(line) for line in args.masks.read_text().splitlines()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    crf = args.crf
    while True:
        encode(render(records, args.sequence, args.title, args.width), args.out, crf)
        mb = args.out.stat().st_size / 2**20
        if mb <= args.max_mb or crf >= 40:
            break
        crf += 4
    present = sum(r["present"] for r in records[1:])
    print(json.dumps({"out": str(args.out), "frames": len(records), "present": present, "mb": round(mb, 2), "crf": crf}))


if __name__ == "__main__":
    main()
