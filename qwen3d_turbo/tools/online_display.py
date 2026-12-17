"""Show a 3D mask over mesh vertices on a live posed RGB-D frame, and which vertices a scan has seen so far.

vertex_map() gives, for one frame, the mesh vertex each pixel shows: vertices are projected with the camera pose, a vertex
counts as seen if the frame's depth agrees within 5 cm (as tools/sam_guided_grounding.py), within a pixel the vertex
nearest the camera wins, and each pixel takes the vertex of the nearest seen pixel within FILL of the frame width (fills
the gaps between projected vertices; boundaries move by at most a pixel). Then a vertex mask M shows as M[vmap] where
vmap >= 0, and the 2D ground truth of an object as instance_ids[vmap] == object. Pure torch + OpenCV, so any env with both
can import it.
"""
import cv2
import numpy as np
import torch

DEPTH_TOL = 0.05  # m
FILL = 6 / 448  # of the frame width


def seen_vertices(coords, depth, intrinsic, pose):
    """Pixel index (row * w + col) of every vertex and whether the frame sees it. coords V x 3, depth h x w (m),
    intrinsic 3 x 3 at the depth size, pose 4 x 4 camera to world (OpenCV axes); torch tensors on one device."""
    cam = (coords - pose[:3, 3]) @ pose[:3, :3]
    z = cam[:, 2]
    uv = cam[:, :2] / z.clamp(min=1e-6)[:, None] * intrinsic.diagonal()[:2] + intrinsic[:2, 2]
    col, row = uv.round().long().unbind(1)
    h, w = depth.shape
    inside = (z > 0) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
    pixel = row.clamp(0, h - 1) * w + col.clamp(0, w - 1)
    sensor = depth.flatten()[pixel]
    return pixel, z, inside & (sensor > 0) & ((sensor - z).abs() < DEPTH_TOL)


def vertex_map(coords, depth, intrinsic, pose, fill=FILL):
    """int64 h x w numpy array: index of the vertex each pixel shows, -1 for none."""
    h, w = depth.shape
    pixel, z, seen = seen_vertices(coords, depth, intrinsic, pose)
    index = torch.nonzero(seen).squeeze(1)
    pixel, z = pixel[index], z[index]
    nearest = torch.full((h * w,), float('inf'), device=z.device).scatter_reduce(0, pixel, z, 'amin')
    win = z == nearest[pixel]
    vmap = torch.full((h * w,), -1, dtype=torch.long, device=z.device)
    vmap[pixel[win]] = index[win]
    vmap = vmap.view(h, w).cpu().numpy()
    hit = vmap >= 0
    if not hit.any():  # nothing seen, e.g. a frame without depth
        return vmap
    # each pixel takes the vertex of the nearest pixel that has one; labels count those pixels in raster order
    distance, label = cv2.distanceTransformWithLabels((~hit).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    filled = vmap[hit][label - 1]
    filled[distance > fill * w] = -1
    return filled


def show(mask, vmap):
    """bool h x w: the pixels whose vertex is in `mask` (bool over all vertices)."""
    return (vmap >= 0) & mask[np.maximum(vmap, 0)]


def first_seen(coords, frames):
    """int32 per vertex: the first frame index that sees it (np.iinfo(int32).max if none). frames: iterable of
    (index, depth, intrinsic, pose) torch tensors on the device of coords, in increasing index."""
    never = np.iinfo(np.int32).max
    first = torch.full((len(coords),), never, dtype=torch.int32, device=coords.device)
    for i, depth, intrinsic, pose in frames:
        seen = seen_vertices(coords, depth, intrinsic, pose)[2]
        first[seen & (first == never)] = i
    return first.cpu().numpy()
