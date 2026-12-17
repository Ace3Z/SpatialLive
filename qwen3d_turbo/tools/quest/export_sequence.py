"""Export a Quest 3 sequence (quest3-stereo-rgbd) in the Replica (NICE-SLAM) layout that tools/sequence_io.py reads, so
the online-masking tools (ground_once.py, sam_guided_grounding.py, track_mask.py, online_chain.py) run on it unchanged.

    python tools/quest/export_sequence.py --data <dataset root> --sequence office_desk_01 --out outputs/quest_cvprw/seq \
        [--mesh outputs/quest_exp/mesh/office_desk_01/mesh.ply] [--voxel 0.02]

Writes OUT/<sequence>/; the tools' SEQUENCE argument is OUT/<sequence>/<sequence>:
  <sequence>/results/frameNNNNNN.jpg   left RGB, centre-cropped from 1280 x 1280 to 1280 x 960 (4:3, rows 160..1119)
  <sequence>/results/depthNNNNNN.png   uint16 mm at 1280 x 960: the Meta depth image nearest in time (depth_index),
                                       reprojected into the RGB camera with its own pose and K (z-buffer, rendered at
                                       320 x 240 and enlarged 4x nearest: the depth itself is 320 x 320)
  <sequence>/traj.txt                  camera-to-world 4 x 4 per frame (OpenCV axes, z-up world), one row of 16 numbers
  <sequence>/frames.csv                index, video_frame, timestamp_ns, depth_index: frame NNNNNN is video frame ...
  cam_params.json                      fx, fy, cx, cy of the cropped frames, depth scale 1000
  <sequence>_mesh.ply                  the scene mesh: --mesh, else a TSDF fusion of every depth frame (tools/quest/mesh.py)

Frames: every left frame with a pose and a depth image (the first and the last 1-3 have no pose), in video order.
Why the crop: sequence_io.to_view centre-crops to 4:3 across the width, which a square frame cannot give; cropping the
height keeps the pixels square and the projection exact, at the cost of the top and bottom 160 rows (12.5 % each).
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quest_experiments import Sequence, render_depth  # noqa: E402

SIZE = 1280
CROP_H = 960
Y0 = (SIZE - CROP_H) // 2
DEPTH_DOWN = 4  # render depth at 320 x 240, then enlarge


def video_frames(path, size=SIZE):
    """(video_frame, RGB uint8 size x size) for every frame of an MP4, streamed."""
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-fps_mode", "passthrough", "-f", "rawvideo",
                             "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = size * size * 3
    i = 0
    while True:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            break
        yield i, np.frombuffer(buf, np.uint8).reshape(size, size, 3)
        i += 1
    proc.wait()


def write_ply(path, verts, colours, faces):
    from plyfile import PlyData, PlyElement
    v = np.empty(len(verts), [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = verts.T
    v["red"], v["green"], v["blue"] = colours[:, :3].T
    f = np.empty(len(faces), [("vertex_indices", "i4", (3,))])
    f["vertex_indices"] = faces
    PlyData([PlyElement.describe(v, "vertex"), PlyElement.describe(f, "face")]).write(str(path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mesh", type=Path, help="existing mesh (PLY with vertex colours and triangles); default: fuse one")
    ap.add_argument("--voxel", type=float, default=0.02, help="TSDF voxel when fusing the mesh")
    args = ap.parse_args()
    seq = Sequence(args.data / args.sequence)
    root = args.out / seq.name
    out = root / seq.name
    (out / "results").mkdir(parents=True, exist_ok=True)

    K = seq.K(SIZE)  # 1280 x 1280
    K[1, 2] -= Y0
    small = K.copy()
    small[:2] /= DEPTH_DOWN
    small[0, 2] = (K[0, 2] + 0.5) / DEPTH_DOWN - 0.5
    small[1, 2] = (K[1, 2] + 0.5) / DEPTH_DOWN - 0.5
    (root / "cam_params.json").write_text(json.dumps({"camera": {
        "w": SIZE, "h": CROP_H, "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2], "scale": 1000.0,
        "source": f"quest3-stereo-rgbd/{seq.name}, left camera, rows {Y0}..{Y0 + CROP_H - 1} of {SIZE} x {SIZE}"}}, indent=2))

    index_of = {int(r["video_frame"]): i for i, r in enumerate(seq.rows)}
    np.savetxt(out / "traj.txt", seq.T.reshape(len(seq.T), 16), fmt="%.8f")
    with open(out / "frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "video_frame", "timestamp_ns", "depth_index"])
        for i, r in enumerate(seq.rows):
            w.writerow([i, r["video_frame"], r["timestamp_ns"], r["depth_index"]])
    coverage = []
    for vf, rgb in video_frames(seq.root / "rgb" / "left.mp4"):
        i = index_of.get(vf)
        if i is None:
            continue
        r = seq.rows[i]
        cv2.imwrite(str(out / "results" / f"frame{i:06d}.jpg"), cv2.cvtColor(rgb[Y0:Y0 + CROP_H], cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        did = r["depth_index"]
        footprint = small[0, 0] / float(seq.depth[did]["fx"]) * 1.5
        d = render_depth(seq.depth_points(did), seq.T[i], small, SIZE // DEPTH_DOWN, footprint)[: CROP_H // DEPTH_DOWN]
        # render_depth draws a square image; the crop's rows are its first CROP_H / 4 (cy already moved by the crop)
        d = np.repeat(np.repeat(d, DEPTH_DOWN, 0), DEPTH_DOWN, 1)
        coverage.append(float((d > 0).mean()))
        cv2.imwrite(str(out / "results" / f"depth{i:06d}.png"), np.clip(np.round(d * 1000), 0, 65535).astype(np.uint16))
        if len(seq._depth_pts) > 64:  # the depth points are cached per depth image; keep memory flat
            seq._depth_pts.clear()
    assert len(coverage) == len(seq.rows), (len(coverage), len(seq.rows))

    if args.mesh:
        from plyfile import PlyData
        ply = PlyData.read(str(args.mesh))
        verts = np.column_stack([ply["vertex"][k] for k in "xyz"]).astype(np.float32)
        colours = np.column_stack([ply["vertex"][k] for k in ("red", "green", "blue")]).astype(np.uint8)
        faces = np.stack(ply["face"]["vertex_indices"]).astype(np.int64)
    else:
        import torch
        from mesh import extract, fuse, largest_components
        with torch.no_grad():
            verts, faces, colours = extract(*fuse(seq, args.voxel))
        faces = faces[largest_components(verts, faces)]
        used = np.unique(faces)
        remap = np.full(len(verts), -1)
        remap[used] = np.arange(len(used))
        verts, colours, faces = verts[used], colours[used], remap[faces]
    write_ply(root / f"{seq.name}_mesh.ply", verts, colours, faces)
    info = {"sequence": seq.name, "frames": len(seq.rows), "video_frames": [int(seq.rows[0]["video_frame"]), int(seq.rows[-1]["video_frame"])],
            "depth_coverage_median": float(np.median(coverage)), "mesh_vertices": len(verts), "mesh_faces": len(faces),
            "mesh": str(args.mesh) if args.mesh else f"TSDF {args.voxel} m"}
    (root / "export.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
