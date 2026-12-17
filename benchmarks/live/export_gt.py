"""Per-frame ground truth and the mesh of a live walk (prepare_walks.py). The instance of each pixel is that of the mesh
vertex it shows (tools/online_display.vertex_map with the frame's depth, K and pose; 5 cm depth test), with the vertices'
instance ids of Qwen-3D's preprocessing (the ground truth of the static benchmark).

    python export_gt.py DATA WALKS SCENE [SCENE ...]           (SAM 3 environment, one GPU)

DATA: the ScanNet++ data root (common.py). Writes WALKS/<scene>/inst/<k>.png (uint16: instance id + 1, 0 = none),
mesh.npz (vertices, colours and triangles of the mesh, first_seen: the first walk frame that sees each vertex) and
segments.npy (segment_mesh of the mesh, as 0..S-1).
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402
from online_display import first_seen, vertex_map  # noqa: E402
from sam_guided_grounding import segment_mesh  # noqa: E402


def export(data, out, scene):
    (out / 'inst').mkdir(exist_ok=True)
    pts = np.asarray(common.points(data, scene))
    coords, labels = pts[:, :3].astype(np.float32), pts[:, 11].astype(np.int64)
    ply = common.read_ply(common.mesh_path(data, scene))
    v = ply['vertex']
    assert np.array_equal(np.column_stack([v['x'], v['y'], v['z']]).astype(np.float32), coords)
    color = np.column_stack([v['red'], v['green'], v['blue']]).astype(np.uint8)
    np.save(out / 'segments.npy', np.unique(segment_mesh(coords, ply['faces']), return_inverse=True)[1].reshape(-1).astype(np.int32))
    poses = np.load(out / 'poses.npy').astype(np.float32)
    Ks = np.load(out / 'K.npy').astype(np.float32)
    depth = lambda i: cv2.imread(str(out / 'depth' / f'{i:06d}.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0  # noqa: E731
    c = torch.from_numpy(coords).cuda()
    ids = torch.from_numpy(np.where(labels >= 0, labels + 1, 0)).cuda()
    for i in range(len(poses)):
        vmap = torch.as_tensor(vertex_map(c, torch.from_numpy(depth(i)).cuda(), torch.from_numpy(Ks[i]).cuda(), torch.from_numpy(poses[i]).cuda())).cuda()
        cv2.imwrite(str(out / 'inst' / f'{i:06d}.png'), torch.where(vmap >= 0, ids[vmap.clamp(min=0)], 0).cpu().numpy().astype(np.uint16))
    first = first_seen(c, ((i, torch.from_numpy(depth(i)).cuda(), torch.from_numpy(Ks[i]).cuda(), torch.from_numpy(poses[i]).cuda()) for i in range(len(poses))))
    np.savez(out / 'mesh.npz', coords=coords, color=color, faces=ply['faces'].astype(np.int32), first_seen=first)
    print(scene, len(poses), 'frames', len(coords), 'vertices', flush=True)


def main():
    data, walks = Path(sys.argv[1]), Path(sys.argv[2])
    for scene in sys.argv[3:]:
        export(data, walks / scene, scene)


if __name__ == '__main__':
    main()
