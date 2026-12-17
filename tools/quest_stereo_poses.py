"""Per-frame camera poses (and nearest depth) for a stereo Quest recording (SceneRecorder, stereo video mode).

    python tools/quest_stereo_poses.py <recording dir> [--head-offset-ms 0]

For every captured frame of each camera (<cam>_capture.csv), the head pose is interpolated in head.csv at the frame's
sensor timestamp (same monotonic clock) and composed with the camera's head-from-camera pose (unity_extrinsics.json).
head.csv rows are Unity's per-frame head poses, predicted for display a little after their timestamp; --head-offset-ms
shifts the head timeline to compensate (positive = the logged pose belongs to a later time).

Writes <cam>_poses.csv: frame_number, sensor_timestamp_ns, Unity world pose (camera looks along +z, +y up),
the same pose as a camera-to-world matrix with an OpenCV camera (x right, y down, z forward) in a right-handed z-up
world (x = Unity x, y = Unity z, z = Unity y), the head-pose interpolation gap, and the depth snapshot nearest in time.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

UNITY_TO_ZUP = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float64)
CV_TO_UNITY_CAM = np.diag([1.0, -1.0, 1.0])


def quat_to_matrix(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def slerp(a, b, t):
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + t * (b - a)
        return q / np.linalg.norm(q)
    theta = np.arccos(d)
    return (np.sin((1 - t) * theta) * a + np.sin(t * theta) * b) / np.sin(theta)


def head_at(times, positions, rotations, t):
    """Interpolated head pose at t, and the distance (s) to the nearer logged pose; None outside the log."""
    i = int(np.searchsorted(times, t))
    if i == 0 or i >= len(times):
        return None
    t0, t1 = times[i - 1], times[i]
    a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
    return positions[i - 1] + a * (positions[i] - positions[i - 1]), slerp(rotations[i - 1], rotations[i], a), min(t - t0, t1 - t)


def opencv_zup(position, rotation):
    T = np.eye(4)
    T[:3, :3] = UNITY_TO_ZUP @ quat_to_matrix(rotation) @ CV_TO_UNITY_CAM
    T[:3, 3] = UNITY_TO_ZUP @ position
    return T


def depth_times(rec: Path):
    rows = [json.loads(line) for line in open(rec / "depth.jsonl") if line.strip()]
    t = np.array([r["timestamp_ns"] / 1e9 if r.get("timestamp_valid") and abs(r["timestamp_ns"] / 1e9 - r["arrived_monotonic"]) < 1
                  else r["arrived_monotonic"] for r in rows])
    order = np.argsort(t)
    return t[order], np.array([rows[i]["index"] for i in order])


def write_poses(rec: Path, head_offset_ms: float = 0.0) -> dict:
    head = list(csv.DictReader(open(rec / "head.csv")))
    times = np.array([float(r["monotonic"]) for r in head]) + head_offset_ms / 1000
    positions = np.array([[float(r[k]) for k in ("px", "py", "pz")] for r in head])
    rotations = np.array([[float(r[k]) for k in ("qx", "qy", "qz", "qw")] for r in head])
    extrinsics = json.loads((rec / "unity_extrinsics.json").read_text())
    d_times, d_index = depth_times(rec) if (rec / "depth.jsonl").exists() else (np.array([]), np.array([]))
    summary = {}
    for cam in ("left", "right"):
        offset_p = np.array(extrinsics[cam]["head_from_camera_position"])
        offset_q = np.array(extrinsics[cam]["head_from_camera_rotation_xyzw"])
        rows, missing, gaps = [], 0, []
        for r in csv.DictReader(open(rec / f"{cam}_capture.csv")):
            ts = int(r["sensor_timestamp_ns"])
            h = head_at(times, positions, rotations, ts / 1e9)
            if h is None:
                missing += 1
                continue
            hp, hq, gap = h
            p = hp + quat_to_matrix(hq) @ offset_p
            q = quat_mul(hq, offset_q)
            T = opencv_zup(p, q)
            row = {"frame_number": r["frame_number"], "sensor_timestamp_ns": ts,
                   "unity_px": p[0], "unity_py": p[1], "unity_pz": p[2],
                   "unity_qx": q[0], "unity_qy": q[1], "unity_qz": q[2], "unity_qw": q[3]}
            for i in range(3):
                for j in range(4):
                    row[f"T{i}{j}"] = T[i, j]
            row["head_gap_ms"] = gap * 1000
            if len(d_times):
                k = int(np.argmin(np.abs(d_times - ts / 1e9)))
                row["depth_index"], row["depth_gap_ms"] = int(d_index[k]), (d_times[k] - ts / 1e9) * 1000
            rows.append(row)
            gaps.append(gap * 1000)
        with open(rec / f"{cam}_poses.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: (f"{v:.7f}" if isinstance(v, float) else v) for k, v in row.items()})
        summary[cam] = {"frames_with_pose": len(rows), "frames_outside_head_log": missing,
                        "head_gap_ms_max": round(max(gaps), 1) if gaps else None}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--head-offset-ms", type=float, default=0.0)
    args = parser.parse_args()
    print(json.dumps(write_poses(args.recording, args.head_offset_ms), indent=2))


if __name__ == "__main__":
    main()
