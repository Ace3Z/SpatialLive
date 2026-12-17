"""Quest 3 stereo RGB-D sequences: export a stereo recording into the dataset format, and check a sequence.

    python tools/quest_dataset.py export <recording dir> <dataset root> <sequence name> [--notes "..."]
    python tools/quest_dataset.py check <sequence dir>

The format is specified in tools/quest_dataset.md (copied to <dataset root>/README.md on export).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quest_stereo_poses as qp  # noqa: E402

DATASET = "quest3-stereo-rgbd"
VERSION = "0.1"
CAMERAS = ("left", "right")
RAW_FILES = ["events.csv", "head.csv", "depth.jsonl", "cameras.json", "unity_extrinsics.json", "stereo_status.json",
             *[f"{c}_{k}.csv" for c in CAMERAS for k in ("capture", "encoded", "events")]]
REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- conversions

def pose_rows(T: np.ndarray) -> dict:
    return {f"T{i}{j}": f"{T[i, j]:.7f}" for i in range(3) for j in range(4)}


def depth_intrinsics(record: dict) -> tuple[float, float, float, float]:
    """Pinhole K (fx, fy, cx, cy) of a Meta depth image once its rows run top-down, pixel centres at integers."""
    w, h = record["width"], record["height"]
    fx = w / (record["tan_left"] + record["tan_right"])
    fy = h / (record["tan_up"] + record["tan_down"])
    # Column c covers tanX = (c + 0.5) / w * (L + R) - L, so pixel u = c has x/z = (u - cx) / fx with cx = L * fx - 0.5.
    cx = record["tan_left"] * fx - 0.5
    cy = record["tan_up"] * fy - 0.5  # after flipping rows: row 0 = top, y down
    return fx, fy, cx, cy


def depth_to_png(src: Path, record: dict, dst: Path):
    metres = np.fromfile(src, dtype="<f4").reshape(record["height"], record["width"])[::-1]  # row 0 = top
    mm = np.where(np.isfinite(metres) & (metres > 0), np.clip(np.round(metres * 1000), 0, 65535), 0).astype(np.uint16)
    Image.fromarray(mm).save(dst)


def unity_pose_to_cv(position, rotation_xyzw) -> np.ndarray:
    return qp.opencv_zup(np.asarray(position, float), np.asarray(rotation_xyzw, float))


# ---------------------------------------------------------------- export

def export(recording: Path, root: Path, name: str, notes: str = "") -> dict:
    if not (recording / "left.mp4").exists():
        raise SystemExit(f"{recording} is not a stereo recording (no left.mp4)")
    seq = root / name
    if seq.exists():
        raise SystemExit(f"{seq} exists; remove it first")
    for sub in ("rgb", "depth", "raw"):
        (seq / sub).mkdir(parents=True)
    for f in RAW_FILES:
        if (recording / f).exists():
            shutil.copy2(recording / f, seq / "raw" / f)

    # Head poses and camera offsets -> per-frame camera poses (as tools/quest_stereo_poses.py).
    head = list(csv.DictReader(open(recording / "head.csv")))
    h_t = np.array([float(r["monotonic"]) for r in head])
    h_p = np.array([[float(r[k]) for k in ("px", "py", "pz")] for r in head])
    h_q = np.array([[float(r[k]) for k in ("qx", "qy", "qz", "qw")] for r in head])
    extr = json.loads((recording / "unity_extrinsics.json").read_text())
    cams = json.loads((recording / "cameras.json").read_text())

    # Depth: PNG + table.
    depth_records = sorted((json.loads(l) for l in open(recording / "depth.jsonl") if l.strip()), key=lambda r: r["index"])
    depth_rows = []
    for r in depth_records:
        ts = int(r["timestamp_ns"]) if r.get("timestamp_valid") and abs(r["timestamp_ns"] / 1e9 - r["arrived_monotonic"]) < 1 \
            else int(round(r["arrived_monotonic"] * 1e9))
        depth_to_png(recording / r["depth"], r, seq / "depth" / f"{r['index']:06d}.png")
        fx, fy, cx, cy = depth_intrinsics(r)
        T = unity_pose_to_cv([r["position_world"][k] for k in "xyz"], [r["rotation_world"][k] for k in "xyzw"])
        depth_rows.append({"depth_index": r["index"], "timestamp_ns": ts, "width": r["width"], "height": r["height"],
                           "fx": f"{fx:.4f}", "fy": f"{fy:.4f}", "cx": f"{cx:.4f}", "cy": f"{cy:.4f}", **pose_rows(T)})
    write_csv(seq / "depth" / "frames.csv", depth_rows)
    d_t = np.array([r["timestamp_ns"] for r in depth_rows], dtype=np.int64)

    # RGB: video copied as is; one table row per video frame, in video order.
    tables, timestamps = {}, {}
    for cam in CAMERAS:
        shutil.copy2(recording / f"{cam}.mp4", seq / "rgb" / f"{cam}.mp4")
        captures = {int(r["sensor_timestamp_ns"]) // 1000: r for r in csv.DictReader(open(recording / f"{cam}_capture.csv"))}
        pts = [int(r["presentation_us"]) for r in csv.DictReader(open(recording / f"{cam}_encoded.csv"))]
        off_p = np.array(extr[cam]["head_from_camera_position"])
        off_q = np.array(extr[cam]["head_from_camera_rotation_xyzw"])
        rows = []
        for i, us in enumerate(pts):
            c = captures.get(us)
            ts = int(c["sensor_timestamp_ns"]) if c else us * 1000
            row = {"video_frame": i, "timestamp_ns": ts, "frame_number": c["frame_number"] if c else "",
                   "exposure_ns": c["exposure_ns"] if c else "", "iso": c["iso"] if c else ""}
            h = qp.head_at(h_t, h_p, h_q, ts / 1e9)
            if h is not None:
                hp, hq, _ = h
                T = qp.opencv_zup(hp + qp.quat_to_matrix(hq) @ off_p, qp.quat_mul(hq, off_q))
                row.update({"pose_valid": 1, **pose_rows(T)})
            else:
                row.update({"pose_valid": 0, **{f"T{a}{b}": "" for a in range(3) for b in range(4)}})
            k = int(np.argmin(np.abs(d_t - ts))) if len(d_t) else -1
            row["depth_index"] = depth_rows[k]["depth_index"] if k >= 0 else ""
            row["depth_dt_ms"] = f"{(d_t[k] - ts) / 1e6:.2f}" if k >= 0 else ""
            rows.append(row)
        tables[cam], timestamps[cam] = rows, np.array([r["timestamp_ns"] for r in rows], dtype=np.int64)
    for cam, other in (("left", "right"), ("right", "left")):
        index = {t: i for i, t in enumerate(timestamps[other].tolist())}
        for row in tables[cam]:
            row["stereo_partner"] = index.get(row["timestamp_ns"], -1)
        write_csv(seq / "rgb" / f"{cam}_frames.csv", tables[cam])

    # Calibration.
    calibration = {"world": "right-handed, z up, metres (x = Unity x, y = Unity z, z = Unity up); origin = headset tracking origin of the session",
                   "camera_convention": "OpenCV: x right, y down, z forward; T = camera-to-world, 3x4 row-major in the frame tables",
                   "rgb": {}, "depth": {}}
    for cam in CAMERAS:
        fx, fy, cx, cy, skew = cams[cam]["lens_intrinsic_calibration_fx_fy_cx_cy_s"]
        T_head = qp.opencv_zup(np.array(extr[cam]["head_from_camera_position"]), np.array(extr[cam]["head_from_camera_rotation_xyzw"]))
        calibration["rgb"][cam] = {
            "camera2_id": cams[cam]["camera_id"], "width": 1280, "height": 1280,
            "K": [[fx, skew, cx], [0, fy, cy], [0, 0, 1]],
            "distortion": cams[cam]["lens_distortion"],
            "head_from_camera_unity": {"position": extr[cam]["head_from_camera_position"], "rotation_xyzw": extr[cam]["head_from_camera_rotation_xyzw"]},
            "head_from_camera_opencv_zup": T_head[:3].tolist(),
            "camera2_lens_pose": {"translation": cams[cam]["lens_pose_translation"], "rotation_xyzw": cams[cam]["lens_pose_rotation_xyzw"]},
            "timestamp_source": cams[cam]["timestamp_source"],
        }
    if depth_rows:
        r0 = depth_rows[0]
        calibration["depth"] = {"sensor": "Meta environment depth (computed from the headset's tracking cameras), left view",
                                "width": r0["width"], "height": r0["height"],
                                "K": [[float(r0["fx"]), 0, float(r0["cx"])], [0, float(r0["fy"]), float(r0["cy"])], [0, 0, 1]],
                                "note": "K and pose are also given per frame in depth/frames.csv"}
    (seq / "calibration.json").write_text(json.dumps(calibration, indent=2))

    # Metadata.
    events = list(csv.DictReader(open(recording / "events.csv")))
    status = json.loads((recording / "stereo_status.json").read_text())
    t0, t1 = int(timestamps["left"][0]), int(timestamps["left"][-1])
    meta = {
        "dataset": DATASET, "format_version": VERSION, "sequence": name, "notes": notes,
        "source_recording": recording.name,
        "recorded_at_utc": datetime.strptime(recording.name, "%Y%m%d-%H%M%S").replace(tzinfo=timezone.utc).isoformat(),
        "device": "Meta Quest 3", "recorder": f"SpatialLive {git_rev()} (SceneRecorder, stereo video mode)",
        "duration_s": round((t1 - t0) / 1e9, 3), "start_timestamp_ns": t0,
        "rgb": {cam: {"frames": len(tables[cam]), "fps": round((len(tables[cam]) - 1) / ((timestamps[cam][-1] - timestamps[cam][0]) / 1e9), 3),
                      "with_pose": sum(r["pose_valid"] for r in tables[cam]),
                      "codec": "HEVC", "bitrate_bps": 40_000_000} for cam in CAMERAS},
        "stereo_pairs_same_timestamp": int(sum(r["stereo_partner"] >= 0 for r in tables["left"])),
        "depth_frames": len(depth_rows),
        "capture_failed_or_lost": sum(c["failed"] + c["lost"] for c in status["cameras"]),
        "app_pauses": sum(e["event"] == "pause" for e in events),
        "known_limitations": [
            "RGB poses are Unity's per-frame head pose (predicted for display) interpolated at the sensor timestamp, times the lens offset; they may be a few ms off in time.",
            "Meta environment depth is coarse (smoothed, ~320 x 320) and comes from a different camera; reproject it with its own pose.",
            "The last 1-3 video frames have no capture metadata (frame_number, exposure) because their results arrived after stop.",
        ],
    }
    (seq / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.copy2(REPO / "tools" / "quest_dataset.md", root / "README.md")
    return meta


def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def git_rev() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------- check

def check(seq: Path) -> list[str]:
    """Problems found (empty = OK). Prints a short report."""
    problems = []
    meta = json.loads((seq / "meta.json").read_text())
    for cam in CAMERAS:
        rows = list(csv.DictReader(open(seq / "rgb" / f"{cam}_frames.csv")))
        packets = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                      "stream=nb_read_packets", "-of", "csv=p=0", str(seq / "rgb" / f"{cam}.mp4")],
                                     capture_output=True, text=True).stdout.strip() or 0)
        if packets != len(rows):
            problems.append(f"{cam}: video has {packets} frames, table {len(rows)}")
        ts = np.array([int(r["timestamp_ns"]) for r in rows])
        if np.any(np.diff(ts) <= 0):
            problems.append(f"{cam}: timestamps not increasing")
        fn = np.array([int(r["frame_number"]) for r in rows if r["frame_number"]])
        dropped = int((np.diff(fn) - 1).sum()) if len(fn) > 1 else 0
        if dropped:
            problems.append(f"{cam}: {dropped} dropped frames (frame-number gaps)")
        gaps = np.diff(ts) / 1e6
        if len(gaps) and gaps.max() > 60:
            problems.append(f"{cam}: longest gap {gaps.max():.0f} ms")
        # The head log starts a moment after the first frame and stops before the cameras do: frames at the
        # ends may lack a pose. One inside the valid run is a problem.
        valid = np.array([r["pose_valid"] == "1" for r in rows])
        inside = np.flatnonzero(valid)
        holes = int((~valid[inside[0]:inside[-1] + 1]).sum()) if len(inside) else len(rows)
        if holes:
            problems.append(f"{cam}: {holes} frames without pose inside the sequence")
        print(f"{cam}: {len(rows)} frames, {dropped} dropped, max gap {gaps.max():.1f} ms, "
              f"{int((~valid).sum())} without pose at the ends, {holes} inside")
    depth = list(csv.DictReader(open(seq / "depth" / "frames.csv")))
    missing = [r["depth_index"] for r in depth if not (seq / "depth" / f"{int(r['depth_index']):06d}.png").exists()]
    if missing:
        problems.append(f"depth: {len(missing)} PNGs missing")
    print(f"depth: {len(depth)} frames, {len(missing)} missing")
    if meta.get("capture_failed_or_lost"):
        problems.append(f"{meta['capture_failed_or_lost']} failed or lost captures")
    print("OK" if not problems else "PROBLEMS:\n  " + "\n  ".join(problems))
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("recording", type=Path)
    e.add_argument("root", type=Path)
    e.add_argument("name")
    e.add_argument("--notes", default="")
    c = sub.add_parser("check")
    c.add_argument("sequence", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        meta = export(args.recording.expanduser(), args.root.expanduser(), args.name, args.notes)
        print(json.dumps({k: meta[k] for k in ("sequence", "duration_s", "rgb", "stereo_pairs_same_timestamp", "depth_frames")}, indent=2))
        sys.exit(1 if check(args.root.expanduser() / args.name) else 0)
    sys.exit(1 if check(args.sequence.expanduser()) else 0)


if __name__ == "__main__":
    main()
