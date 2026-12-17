"""Meshes and input views of the Quest sequences, for looking at the scenes Qwen-3D was run on.

    python tools/quest/mesh.py --data <dataset root> --exp outputs/quest_exp --out outputs/quest_exp/mesh [--voxel 0.02]

Per sequence:
  mesh.ply / mesh.glb   TSDF fusion of every depth frame at its own pose, coloured from the nearest left RGB frame,
                        marching cubes (pytorch3d). Only for looking at: Qwen-3D never sees this mesh.
  points.bin            Qwen-3D's actual 3D input in the reference run (5 cm fused points): float32 xyz, uint8 rgb
  viewer.json           queries, reference mask indices on the points and transferred to the mesh vertices
  render_*.png          mesh, mesh with masks, input points (same virtual camera) and the 32 input views
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quest_experiments import Sequence, pose_of  # noqa: E402

COLOURS = np.array([(255, 64, 200), (60, 200, 255), (255, 200, 40), (120, 230, 110), (255, 120, 60),
                    (170, 120, 255), (240, 240, 240)], np.float32)


def depth_frames(seq):
    for did, row in seq.depth.items():
        mm = np.asarray(Image.open(seq.root / "depth" / f"{int(did):06d}.png")).astype(np.float32) / 1000
        K = np.array([[float(row["fx"]), 0, float(row["cx"])], [0, float(row["fy"]), float(row["cy"])], [0, 0, 1]])
        yield did, int(row["timestamp_ns"]), mm, K, pose_of(row)


def fuse(seq, voxel, trunc_vox=3.0, max_depth=4.0, rgb_size=512, dev="cuda"):
    # Bounds from a subsample of all depth points.
    pts = np.concatenate([seq.depth_points(d) for d in seq.depth_ids[::10]])
    cams = seq.T[:, :3, 3]
    lo = np.maximum(np.percentile(pts, 0.5, axis=0), cams.min(0) - max_depth + 0.5) - 0.1
    hi = np.minimum(np.percentile(pts, 99.5, axis=0), cams.max(0) + max_depth - 0.5) + 0.1
    dims = np.ceil((hi - lo) / voxel).astype(int)  # x, y, z
    print(seq.name, "grid", dims.tolist(), f"{np.prod(dims) / 1e6:.1f} M voxels", flush=True)
    zz, yy, xx = torch.meshgrid(*(torch.arange(n, device=dev) for n in dims[::-1]), indexing="ij")
    centres = torch.stack([xx, yy, zz], -1).reshape(-1, 3).float() * voxel + torch.tensor(lo, device=dev).float() + voxel / 2
    n = centres.shape[0]
    tsdf = torch.ones(n, device=dev)
    weight = torch.zeros(n, device=dev)
    colour = torch.zeros(n, 3, device=dev)
    cweight = torch.zeros(n, device=dev)
    trunc = trunc_vox * voxel

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(seq.root / "rgb" / "left.mp4"), "-vf", f"scale={rgb_size}:{rgb_size}",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    video = torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, rgb_size, rgb_size, 3).copy()).to(dev)
    Krgb = torch.tensor(seq.K(rgb_size), device=dev).float()
    vf_of = np.array([int(r["video_frame"]) for r in seq.rows])

    def project(T, K, H, W):
        T = torch.tensor(T, device=dev).float()
        cam = (centres - T[:3, 3]) @ T[:3, :3]
        z = cam[:, 2]
        u = torch.round(K[0, 0] * cam[:, 0] / z.clamp(min=1e-6) + K[0, 2]).long()
        v = torch.round(K[1, 1] * cam[:, 1] / z.clamp(min=1e-6) + K[1, 2]).long()
        ok = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        return z, u.clamp(0, W - 1), v.clamp(0, H - 1), ok

    for k, (did, t, depth, K, T) in enumerate(depth_frames(seq)):
        d = torch.from_numpy(depth).to(dev)
        z, u, v, ok = project(T, torch.tensor(K, device=dev).float(), *depth.shape)
        dm = d[v, u]
        sdf = dm - z
        upd = ok & (dm > 0) & (dm < max_depth) & (sdf > -trunc)
        val = (sdf / trunc).clamp(max=1.0)
        tsdf[upd] = (tsdf[upd] * weight[upd] + val[upd]) / (weight[upd] + 1)
        weight[upd] += 1
        near = upd & (sdf.abs() < trunc)
        i = int(np.argmin(np.abs(seq.t - t)))
        zc, uc, vc, okc = project(seq.T[i], Krgb, rgb_size, rgb_size)
        c = near & okc
        colour[c] += video[vf_of[i]][vc[c], uc[c]].float()
        cweight[c] += 1
    del video
    shape = tuple(dims[::-1].tolist())  # z, y, x
    return (tsdf.reshape(shape), weight.reshape(shape), (colour / cweight.clamp(min=1)[:, None]).reshape(*shape, 3),
            cweight.reshape(shape), lo.astype(np.float32), voxel)


def extract(tsdf, weight, colour, cweight, lo, voxel):
    from pytorch3d.ops.marching_cubes import marching_cubes
    vol = torch.where(weight > 0, tsdf, torch.ones_like(tsdf))
    verts, faces = marching_cubes(vol[None], 0.0, return_local_coords=False)
    v, f = verts[0], faces[0]  # v in (x, y, z) voxel-index units
    Z, Y, X = tsdf.shape
    # Keep cubes whose eight corners were all observed (drops the shell between observed and unobserved space).
    fl = v.floor().long()
    good = torch.ones(len(v), dtype=torch.bool, device=v.device)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                x = (fl[:, 0] + dx).clamp(0, X - 1); y = (fl[:, 1] + dy).clamp(0, Y - 1); z = (fl[:, 2] + dz).clamp(0, Z - 1)
                good &= weight[z, y, x] > 0
    vi0 = v.round().long()
    good &= cweight[vi0[:, 2].clamp(0, Z - 1), vi0[:, 1].clamp(0, Y - 1), vi0[:, 0].clamp(0, X - 1)] > 0  # seen in colour
    keepf = good[f].all(1)
    f = f[keepf]
    # Orient faces by the TSDF gradient (pytorch3d's winding is not consistent).
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    nrm = torch.cross(b - a, c - a, dim=1)
    cen = ((a + b + c) / 3).round().long()
    cx, cy, cz = cen[:, 0].clamp(1, X - 2), cen[:, 1].clamp(1, Y - 2), cen[:, 2].clamp(1, Z - 2)
    grad = torch.stack([vol[cz, cy, cx + 1] - vol[cz, cy, cx - 1], vol[cz, cy + 1, cx] - vol[cz, cy - 1, cx],
                        vol[cz + 1, cy, cx] - vol[cz - 1, cy, cx]], 1)
    flip = (nrm * grad).sum(1) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    # Drop unused vertices.
    used = torch.zeros(len(v), dtype=torch.bool, device=v.device)
    used[f.flatten()] = True
    remap = torch.cumsum(used.long(), 0) - 1
    f = remap[f]
    v = v[used]
    vi = v.round().long()
    col = colour[vi[:, 2].clamp(0, Z - 1), vi[:, 1].clamp(0, Y - 1), vi[:, 0].clamp(0, X - 1)]
    world = v * voxel + torch.tensor(lo, device=v.device) + voxel / 2
    return world.cpu().numpy(), f.cpu().numpy().astype(np.int64), col.clamp(0, 255).cpu().numpy().astype(np.uint8)


def largest_components(verts, faces, min_faces=200):
    import trimesh
    m = trimesh.Trimesh(verts, faces, process=False)
    labels = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(faces))
    counts = np.bincount(labels)
    return np.isin(labels, np.flatnonzero(counts >= min_faces))


def view_camera(seq, verts, floor):
    """A "dollhouse" camera: above the scene, pulled back towards where the walk was recorded, looking down ~55 deg."""
    p = seq.T[:, :3, 3].mean(0)
    c = np.median(verts, 0)
    c[2] = floor + 0.6
    back = p - c
    back[2] = 0
    back /= max(np.linalg.norm(back), 1e-6)
    r = float(np.percentile(np.linalg.norm(verts[:, :2] - c[:2], axis=1), 85))
    eye = c + back * (1.0 * r) + np.array([0, 0, 1.45 * r])
    return eye, c


def below(verts, faces, floor, height=2.0):
    """Faces with a vertex lower than floor + height (cuts the ceiling and upper walls for a view from above)."""
    return (verts[faces][:, :, 2].min(1) < floor + height)


def render(verts, faces, vcol, points, pcol, eye, at, size=(1200, 1200), dev="cuda"):
    from pytorch3d.renderer import (AlphaCompositor, AmbientLights, FoVPerspectiveCameras, HardPhongShader, MeshRasterizer,
                                    MeshRenderer, PointsRasterizationSettings, PointsRasterizer, PointsRenderer,
                                    RasterizationSettings, TexturesVertex, look_at_view_transform)
    from pytorch3d.structures import Meshes, Pointclouds
    R, T = look_at_view_transform(eye=torch.tensor(eye[None]).float(), at=torch.tensor(at[None]).float(),
                                  up=torch.tensor([[0.0, 0, 1]]))
    cams = FoVPerspectiveCameras(R=R, T=T, fov=60, device=dev)
    out = {}
    if verts is not None:
        mesh = Meshes([torch.tensor(verts, device=dev).float()], [torch.tensor(faces, device=dev)],
                      textures=TexturesVertex([torch.tensor(vcol, device=dev).float() / 255]))
        r = MeshRenderer(MeshRasterizer(cams, RasterizationSettings(image_size=size, faces_per_pixel=1, bin_size=0)),
                         HardPhongShader(dev, cams, AmbientLights(device=dev)))
        img = r(mesh)[0, ..., :3].clamp(0, 1)
        bg = r(mesh)[0, ..., 3] == 0
        img[bg] = torch.tensor([0.96, 0.955, 0.94], device=dev)
        out["mesh"] = (img.cpu().numpy() * 255).astype(np.uint8)
    if points is not None:
        pc = Pointclouds([torch.tensor(points, device=dev).float()], features=[torch.tensor(pcol, device=dev).float() / 255])
        r = PointsRenderer(PointsRasterizer(cams, PointsRasterizationSettings(image_size=size, radius=0.008, points_per_pixel=4, bin_size=0)),
                           AlphaCompositor(background_color=(0.96, 0.955, 0.94)))
        out["points"] = (r(pc)[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return out


def shade(verts, faces, vcol):
    """Bake simple lighting into vertex colours (the web viewer and the renders show colours unlit)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-9
    light = np.array([0.3, -0.4, 0.86]); light /= np.linalg.norm(light)
    s = 0.62 + 0.38 * np.clip(vn @ light, 0, 1)
    return np.clip(vcol * s[:, None], 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--voxel", type=float, default=0.02)
    ap.add_argument("--queries", type=json.loads, default={})
    args = ap.parse_args()
    import trimesh
    from scipy.spatial import cKDTree
    for sdir in sorted(p for p in args.data.iterdir() if (p / "meta.json").exists()):
        seq = Sequence(sdir)
        out = args.out / seq.name
        out.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            verts, faces, vcol = extract(*fuse(seq, args.voxel))
        keep = largest_components(verts, faces)
        faces = faces[keep]
        used = np.unique(faces)
        remap = np.full(len(verts), -1); remap[used] = np.arange(len(used))
        verts, vcol, faces = verts[used], vcol[used], remap[faces]
        print(seq.name, f"{len(verts):,} vertices, {len(faces):,} faces", flush=True)
        lit = shade(verts, faces, vcol.astype(np.float32))
        floor = float(np.percentile(verts[:, 2], 2))
        cut = faces[below(verts, faces, floor)]
        trimesh.Trimesh(verts, faces, vertex_colors=vcol, process=False).export(out / "mesh.ply")
        trimesh.Trimesh(verts, cut, vertex_colors=lit, process=False).export(out / "mesh.glb")  # ceiling cut, unused verts kept for mask indices

        m = np.load(args.exp / "reference" / f"{seq.name}__ref" / "masks.npz")
        pts, pcol = m["coords"].astype(np.float32), np.clip(m["colours"], 0, 255).astype(np.uint8)
        queries = list(m["queries"])
        pmask = {q: np.flatnonzero(m["probs"][i][0] > 0.5) for i, q in enumerate(queries)}
        d, nn = cKDTree(pts).query(verts, k=1, distance_upper_bound=0.06)
        ok = np.isfinite(d)
        vmask = {}
        for q in queries:
            lab = np.zeros(len(pts), bool); lab[pmask[q]] = True
            vmask[q] = np.flatnonzero(ok & lab[np.where(ok, nn, 0)])
        with open(out / "points.bin", "wb") as fh:
            fh.write(pts.tobytes()); fh.write(pcol.tobytes())
        (out / "viewer.json").write_text(json.dumps({
            "sequence": seq.name, "points": len(pts), "voxel_m": args.voxel, "queries": queries,
            "point_masks": {q: pmask[q].tolist() for q in queries}, "mesh_masks": {q: vmask[q].tolist() for q in queries},
            "video_frames": [int(x) for x in m["video_frames"]], "floor_z": floor}))

        eye, at = view_camera(seq, verts[np.unique(cut)], floor)
        low = pts[:, 2] < floor + 2.0
        shown = args.queries.get(seq.name, queries[:4])
        mcol = lit.astype(np.float32).copy()
        pmcol = pcol.astype(np.float32).copy()
        for q, c in zip(shown, COLOURS):
            mcol[vmask[q]] = 0.3 * mcol[vmask[q]] + 0.7 * c
            pmcol[pmask[q]] = c
        r = render(verts, cut, lit, pts[low], pcol[low], eye, at)
        Image.fromarray(r["mesh"]).save(out / "render_mesh.png")
        Image.fromarray(r["points"]).save(out / "render_points.png")
        r = render(verts, cut, mcol.astype(np.uint8), pts[low], pmcol[low].astype(np.uint8), eye, at)
        Image.fromarray(r["mesh"]).save(out / "render_mesh_masks.png")
        Image.fromarray(r["points"]).save(out / "render_points_masks.png")
        (out / "render_queries.json").write_text(json.dumps(shown))
        # The 32 views Qwen-3D got, 8 x 4.
        vfs = [int(x) for x in m["video_frames"]]
        tiles = seq.frames(vfs, 224)
        sheet = Image.new("RGB", (224 * 8, 224 * ((len(tiles) + 7) // 8)), (20, 24, 33))
        for k, t in enumerate(tiles):
            sheet.paste(Image.fromarray(t), ((k % 8) * 224, (k // 8) * 224))
        sheet.save(out / "render_views.jpg", quality=90)
        print(seq.name, "done", flush=True)


if __name__ == "__main__":
    main()
