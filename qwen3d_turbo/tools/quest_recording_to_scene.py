"""Turn a Quest scene recording (the app's SceneRecorder, unity/Assets/Positioning/Scripts/SceneRecorder.cs) into a ScanNet-style scene.

    python tools/quest_recording_to_scene.py <recording dir> <scene dir> [--every 1] [--max-depth-gap-ms 50]

Input (pulled from the headset): frames.jsonl + rgb/<n>.jpg (every recorded camera image, with intrinsics and
RGB camera pose), depth.jsonl + depth/<n>.bin (every Meta depth snapshot with its own camera pose), head.csv.
All poses are in Unity world space. Each kept RGB frame is paired with the depth snapshot nearest in time.

Output:
    color/<n>.jpg            the RGB frames as recorded
    depth/<n>.png            uint16 millimetres along the RGB optical axis, at --depth-size, 0 = no depth
    pose/<n>.txt             4x4 camera-to-world; OpenCV camera (x right, y down, z forward),
                             right-handed z-up world (x = Unity x, y = Unity z, z = Unity up)
    intrinsic/<n>.txt        4x4 K of the depth image (same camera as color, scaled)
    intrinsic/intrinsic_color.txt, intrinsic/intrinsic_depth.txt   K of the first frame
    points.ply               fused coloured points (voxel-downsampled), to inspect in any viewer
    preview/<n>.jpg          depth drawn over a few RGB frames, to check the alignment by eye
    frames.csv               per considered RGB frame: depth pairing gap, head speed, neighbour depth error
    summary.json             rates, timing gaps, depth coverage, and depth agreement between neighbouring frames

The math mirrors unity/Assets/Positioning/Scripts/DepthSnapshot.cs and CameraModel.cs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# Unity world (x right, y up, z forward; left-handed) -> right-handed z-up world.
UNITY_TO_ZUP = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float64)
# OpenCV camera (y down) -> Unity camera (y up).
CV_TO_UNITY_CAM = np.diag([1.0, -1.0, 1.0])
MAX_DEPTH_M = 8.0


def quat_to_matrix(q) -> np.ndarray:
    """Rotation matrix of a Unity quaternion {x, y, z, w} (the component formula holds in either handedness)."""
    x, y, z, w = (float(q[k]) for k in "xyzw")
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def vec(v) -> np.ndarray:
    return np.array([float(v["x"]), float(v["y"]), float(v["z"])])


@dataclass
class RgbCamera:
    """Pinhole camera of one frame in Unity terms: pixels top-left origin, camera y up."""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray  # camera -> Unity world
    t: np.ndarray

    @classmethod
    def from_capture(cls, capture: dict) -> "RgbCamera":
        w, h = int(capture["image_width"]), int(capture["image_height"])
        cal = capture.get("calibration_resolution") or {}
        sx = w / cal["x"] if cal.get("x", 0) > 0 else 1.0
        sy = h / cal["y"] if cal.get("y", 0) > 0 else 1.0
        f, p = capture["focal_length_px"], capture["principal_point_px"]
        return cls(w, h, f["x"] * sx, f["y"] * sy, (p["x"] + 0.5) * sx - 0.5, (p["y"] + 0.5) * sy - 0.5,
                   quat_to_matrix(capture["camera_rotation_world"]), vec(capture["camera_position_world"]))

    def scaled(self, width: int, height: int) -> "RgbCamera":
        sx, sy = width / self.width, height / self.height
        return RgbCamera(width, height, self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5,
                         (self.cy + 0.5) * sy - 0.5, self.R, self.t)

    def K(self) -> np.ndarray:
        K = np.eye(4)
        K[0, 0], K[1, 1], K[0, 2], K[1, 2] = self.fx, self.fy, self.cx, self.cy
        return K

    def pose_zup_opencv(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = UNITY_TO_ZUP @ self.R @ CV_TO_UNITY_CAM
        T[:3, 3] = UNITY_TO_ZUP @ self.t
        return T


@dataclass
class DepthFrame:
    """Meta environment depth: metres along the depth camera's forward axis, row 0 = bottom."""
    metres: np.ndarray  # (H, W)
    tan_left: float
    tan_right: float
    tan_up: float
    tan_down: float
    R: np.ndarray
    t: np.ndarray

    def world_points(self) -> np.ndarray:
        h, w = self.metres.shape
        cols, rows = np.meshgrid(np.arange(w), np.arange(h))
        d = self.metres
        ok = np.isfinite(d) & (d > 0) & (d < MAX_DEPTH_M)
        tx = (cols[ok] + 0.5) / w * (self.tan_left + self.tan_right) - self.tan_left
        ty = (rows[ok] + 0.5) / h * (self.tan_up + self.tan_down) - self.tan_down
        local = np.stack([tx, ty, np.ones_like(tx)], axis=1) * d[ok][:, None]
        return local @ self.R.T + self.t

    def angular_texel(self) -> float:
        h, w = self.metres.shape
        return max((self.tan_left + self.tan_right) / w, (self.tan_up + self.tan_down) / h)


def load_depth(recording: Path, record: dict) -> DepthFrame:
    w, h = int(record["width"]), int(record["height"])
    metres = np.fromfile(recording / record["depth"], dtype="<f4")
    if metres.size != w * h:
        raise ValueError(f"{record['depth']}: {metres.size} values for {w}x{h}")
    return DepthFrame(metres.reshape(h, w), record["tan_left"], record["tan_right"], record["tan_up"],
                      record["tan_down"], quat_to_matrix(record["rotation_world"]), vec(record["position_world"]))


def camera_seconds(timestamp: float) -> float:
    """Quest image timestamps are ns of the monotonic clock although the field says seconds."""
    return timestamp / 1e9 if timestamp > 1e7 else timestamp


def depth_time(record: dict) -> tuple[float, str]:
    """The depth frame's own timestamp if it is on the monotonic clock, else when it reached the app."""
    if record.get("timestamp_valid"):
        own = record["timestamp_ns"] / 1e9
        if abs(own - record["arrived_monotonic"]) < 1.0:
            return own, "depth_timestamp"
    return record["arrived_monotonic"], "arrival"


def project(camera: RgbCamera, world: np.ndarray):
    """Pixel (x, y) and depth along the optical axis of Unity-world points, Unity camera convention."""
    local = (world - camera.t) @ camera.R  # R^T (p - t)
    z = local[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = camera.cx + camera.fx * local[:, 0] / z
        y = camera.cy - camera.fy * local[:, 1] / z
    return x, y, z


def depth_in_rgb_view(depth: DepthFrame, camera: RgbCamera) -> np.ndarray:
    """Forward-splat depth texels into the camera with a z-buffer; NaN where nothing lands."""
    out = np.full((camera.height, camera.width), np.nan, dtype=np.float32)
    world = depth.world_points()
    if len(world) == 0:
        return out
    x, y, z = project(camera, world)
    ok = (z > 1e-3) & np.isfinite(x) & np.isfinite(y)
    x, y, z = x[ok], y[ok], z[ok]
    # Each texel covers about this many output pixels at any distance; splat that footprint.
    k = max(1, int(math.ceil(depth.angular_texel() * max(camera.fx, camera.fy))))
    x0 = np.round(x - (k - 1) / 2).astype(np.int64)
    y0 = np.round(y - (k - 1) / 2).astype(np.int64)
    zbuf = np.full(out.shape, np.inf, dtype=np.float32)  # nearest point wins
    for dy in range(k):
        for dx in range(k):
            px, py = x0 + dx, y0 + dy
            inside = (px >= 0) & (px < camera.width) & (py >= 0) & (py < camera.height)
            np.minimum.at(zbuf, (py[inside], px[inside]), z[inside].astype(np.float32))
    return np.where(np.isfinite(zbuf), zbuf, np.nan).astype(np.float32)


def backproject_zup(depth: np.ndarray, camera: RgbCamera, stride: int = 1):
    """Points of an RGB-view depth image in the z-up world, via the written pose and K (checks both)."""
    h, w = depth.shape
    ys, xs = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[ys, xs]
    ok = np.isfinite(d) & (d > 0)
    xs, ys, d = xs[ok], ys[ok], d[ok]
    cam = np.stack([(xs - camera.cx) / camera.fx * d, (ys - camera.cy) / camera.fy * d, d], axis=1)
    T = camera.pose_zup_opencv()
    return cam @ T[:3, :3].T + T[:3, 3], (ys, xs)


def neighbour_agreement(a_depth, a_cam, b_depth, b_cam, stride=4):
    """Median |depth difference| (m) of frame a's points seen by frame b, and the fraction compared."""
    pts, _ = backproject_zup(a_depth, a_cam, stride)
    if len(pts) == 0:
        return float("nan"), 0.0
    unity = pts @ UNITY_TO_ZUP  # UNITY_TO_ZUP is its own inverse
    x, y, z = project(b_cam, unity)
    xi, yi = np.round(x).astype(np.int64), np.round(y).astype(np.int64)
    inside = (z > 0) & (xi >= 0) & (xi < b_cam.width) & (yi >= 0) & (yi < b_cam.height)
    ref = np.full(len(z), np.nan)
    ref[inside] = b_depth[yi[inside], xi[inside]]
    both = np.isfinite(ref)
    if not both.any():
        return float("nan"), 0.0
    return float(np.median(np.abs(ref[both] - z[both]))), float(both.mean())


def colourize(metres: np.ndarray, max_m: float = 4.0) -> np.ndarray:
    stops = np.array([[255, 0, 0], [255, 255, 0], [0, 255, 0], [0, 255, 255], [0, 0, 255]], dtype=np.float32)
    t = np.clip(np.nan_to_num(metres, nan=0) / max_m, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    f = (t - i)[..., None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def write_ply(path: Path, points: np.ndarray, colours: np.ndarray):
    data = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data["x"], data["y"], data["z"] = points.T
    data["red"], data["green"], data["blue"] = colours.T
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())


def read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted(rows, key=lambda r: r["index"])


def angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def convert(recording: Path, out: Path, depth_size: int = 640, every: int = 1, max_depth_gap_ms: float = 50,
            previews: int = 6, voxel: float = 0.02, cloud_frames: int = 300, agreement_stride: int = 8) -> dict:
    """Pair every `every`-th RGB frame with the depth snapshot nearest in time and write the scene.
    Frames whose nearest depth is more than max_depth_gap_ms away are left out (listed in frames.csv)."""
    frames = read_jsonl(recording / "frames.jsonl")
    depths = read_jsonl(recording / "depth.jsonl")
    if not frames or not depths:
        raise ValueError(f"{len(frames)} frames and {len(depths)} depth snapshots: nothing to pair")
    timed = [depth_time(d) for d in depths]
    d_times = np.array([t for t, _ in timed])
    d_order = np.argsort(d_times)
    d_sorted = d_times[d_order]
    for sub in ("color", "depth", "pose", "intrinsic", "preview"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    rgb_times = np.array([camera_seconds(f["capture"]["sensor_timestamp_seconds"]) for f in frames])
    cams_full = [RgbCamera.from_capture(f["capture"]) for f in frames]
    rows, kept = [], []
    for i in range(0, len(frames), every):
        t = rgb_times[i]
        j = int(np.clip(np.searchsorted(d_sorted, t), 1, len(d_sorted) - 1)) if len(d_sorted) > 1 else 0
        if len(d_sorted) > 1 and abs(d_sorted[j - 1] - t) <= abs(d_sorted[j] - t):
            j -= 1
        k = int(d_order[j])
        gap_ms = (d_times[k] - t) * 1000
        # Head speed around this frame, from neighbouring RGB poses.
        a, b = max(0, i - 1), min(len(frames) - 1, i + 1)
        dt = rgb_times[b] - rgb_times[a]
        turn = angle_deg(cams_full[a].R, cams_full[b].R) / dt if dt > 0 else float("nan")
        move = float(np.linalg.norm(cams_full[b].t - cams_full[a].t) / dt) if dt > 0 else float("nan")
        row = {"frame": frames[i]["index"], "rgb_time_s": round(float(t - rgb_times[0]), 4), "depth": depths[k]["index"],
               "depth_gap_ms": round(gap_ms, 1), "depth_time_source": timed[k][1],
               "rgb_age_at_grab_ms": round((frames[i]["grabbed_monotonic"] - t) * 1000, 1),
               "turn_deg_s": round(turn, 1), "move_m_s": round(move, 3), "scene_frame": "", "neighbour_error_m": ""}
        rows.append(row)
        if abs(gap_ms) <= max_depth_gap_ms:
            kept.append((i, k, row))
    if not kept:
        raise ValueError(f"no frame has depth within {max_depth_gap_ms} ms")

    voxels: dict[tuple, tuple] = {}
    coverage, agreements = [], []
    previous = None
    preview_every = max(1, len(kept) // max(1, previews))
    cloud_every = max(1, len(kept) // max(1, cloud_frames))
    for n, (i, k, row) in enumerate(kept):
        frame, name = frames[i], f"{n:06d}"
        row["scene_frame"] = name
        full = cams_full[i].scaled(int(frame["width"]), int(frame["height"]))
        scale = depth_size / max(full.width, full.height)
        cam = full.scaled(round(full.width * scale), round(full.height * scale))
        depth = depth_in_rgb_view(load_depth(recording, depths[k]), cam)
        coverage.append(float(np.isfinite(depth).mean()))

        shutil.copyfile(recording / frame["rgb"], out / "color" / f"{name}.jpg")
        mm = np.where(np.isfinite(depth), np.clip(depth * 1000, 0, 65535), 0).astype(np.uint16)
        Image.fromarray(mm).save(out / "depth" / f"{name}.png")
        np.savetxt(out / "pose" / f"{name}.txt", cam.pose_zup_opencv(), fmt="%.8f")
        np.savetxt(out / "intrinsic" / f"{name}.txt", cam.K(), fmt="%.6f")
        if n == 0:
            np.savetxt(out / "intrinsic" / "intrinsic_color.txt", full.K(), fmt="%.6f")
            np.savetxt(out / "intrinsic" / "intrinsic_depth.txt", cam.K(), fmt="%.6f")

        need_rgb = n % cloud_every == 0 or n % preview_every == 0
        if need_rgb:
            rgb = np.asarray(Image.open(recording / frame["rgb"]).convert("RGB").resize((cam.width, cam.height)))
        if n % cloud_every == 0:
            pts, (ys, xs) = backproject_zup(depth, cam, stride=2)
            for key, colour in zip(map(tuple, np.floor(pts / voxel).astype(np.int64)), rgb[ys, xs]):
                voxels.setdefault(key, colour)
        if n % preview_every == 0:
            over = np.where(np.isfinite(depth)[..., None], (0.45 * rgb + 0.55 * colourize(depth)), rgb)
            Image.fromarray(over.astype(np.uint8)).save(out / "preview" / f"{name}.jpg", quality=85)
        if previous is not None:
            err, overlap = neighbour_agreement(depth, cam, *previous, stride=agreement_stride)
            agreements.append((err, overlap))
            row["neighbour_error_m"] = round(err, 4) if math.isfinite(err) else ""
        previous = (depth, cam)

    if voxels:
        keys = np.array(list(voxels.keys()), dtype=np.float64)
        write_ply(out / "points.ply", (keys + 0.5) * voxel, np.array(list(voxels.values()), dtype=np.uint8))
    with open(out / "frames.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    errs = [e for e, _ in agreements if math.isfinite(e)]
    gaps = np.abs([r["depth_gap_ms"] for r in rows])
    rgb_gaps = np.diff(rgb_times) * 1000
    pct = lambda v, q: float(np.percentile(v, q)) if len(v) else None
    summary = {
        "rgb_frames_recorded": len(frames),
        "depth_snapshots_recorded": len(depths),
        "scene_frames": len(kept),
        "every": every,
        "max_depth_gap_ms": max_depth_gap_ms,
        "duration_s": float(rgb_times[-1] - rgb_times[0]),
        "rgb_fps": float((len(frames) - 1) / (rgb_times[-1] - rgb_times[0])) if len(frames) > 1 else None,
        "rgb_gap_ms_median": pct(rgb_gaps, 50), "rgb_gap_ms_max": float(rgb_gaps.max()) if len(rgb_gaps) else None,
        "depth_fps": float((len(depths) - 1) / (d_sorted[-1] - d_sorted[0])) if len(depths) > 1 else None,
        "depth_time_source": sorted({s for _, s in timed}),
        "depth_gap_ms_median": pct(gaps, 50), "depth_gap_ms_p90": pct(gaps, 90),
        "rgb_size": [full.width, full.height],
        "depth_size": [cam.width, cam.height],
        "depth_coverage_median": float(np.median(coverage)),
        "neighbour_depth_error_m_median": pct(errs, 50),
        "neighbour_depth_error_m_p90": pct(errs, 90),
        "neighbour_overlap_median": pct([o for _, o in agreements], 50),
        "path_length_m": float(sum(np.linalg.norm(cams_full[a].t - cams_full[a + 1].t) for a in range(len(frames) - 1))),
        "points": len(voxels),
        "world": "right-handed z-up: x = Unity x, y = Unity z, z = Unity y; metres",
        "camera": "OpenCV (x right, y down, z forward); pose = camera-to-world",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--depth-size", type=int, default=640, help="long side of the depth images (px)")
    parser.add_argument("--every", type=int, default=1, help="keep every n-th RGB frame")
    parser.add_argument("--max-depth-gap-ms", type=float, default=50,
                        help="leave out frames whose nearest depth snapshot is further away in time")
    parser.add_argument("--previews", type=int, default=6)
    parser.add_argument("--voxel", type=float, default=0.02, help="points.ply voxel size (m)")
    args = parser.parse_args()
    print(json.dumps(convert(args.recording, args.scene, args.depth_size, args.every, args.max_depth_gap_ms, args.previews, args.voxel), indent=2))


if __name__ == "__main__":
    main()
