"""Read a posed RGB-D sequence (Replica rendered by NICE-SLAM, or a raw ARKitScenes scene), turn frames into Qwen-3D
grounding views and draw a mask on a frame. Shared by tools/ground_once.py and tools/track_mask.py.

SEQUENCE: Replica rendered by NICE-SLAM (.../Replica/room0: results/, traj.txt; ../cam_params.json and ../room0_mesh.ply,
whose vertices are those of the benchmark's ground truth), or a raw ARKitScenes scene (.../41069025: lowres_wide frames that
have their own pose, i.e. 10 Hz; frames whose depth misses the ARKit mesh by more than 3 cm median are dropped: ARKit pose
glitches).
"""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

FPS = 30
VIEWS = 24
STRIDE = 20  # Qwen-3D's preparation keeps every 20th frame (ScanNet's frame_skip; ScanNet++ iPhone: 30)
MAX_VIEWS = 450  # Qwen-3D's MAX_FRAME_NUM at test time
VIEW_W, VIEW_H = 448, 336  # model input, after a centre crop to 4:3
TINT = np.array([0, 200, 255])  # BGR


def read_depth(seq, i):
    return cv2.imread(str(seq['depth'][i]), cv2.IMREAD_UNCHANGED).astype(np.float32) / float(seq['scale'])


def read_frame(seq, i):
    return cv2.cvtColor(cv2.imread(str(seq['rgb'][i])), cv2.COLOR_BGR2RGB), read_depth(seq, i)


def prefetch(read, items, chunk=64):
    """read(item) for each item in order, read by 16 threads at most `chunk` items ahead (frames are big)."""
    with ThreadPoolExecutor(16) as pool:
        for k in range(0, len(items), chunk):
            yield from pool.map(read, items[k:k + chunk])


def view_frames(g, stride=STRIDE):
    """Frame indices of the grounding views of a question on frame g, by Qwen-3D's test-time rule: every prepared frame
    (0, stride, 2 stride, ... <= g) and, if there are more than MAX_VIEWS, MAX_VIEWS of them evenly spaced
    (dataset_mapper_scannet.subsample_frames, SAMPLING_STRATEGY consecutive). stride=None: VIEWS frames spread evenly
    over 0..g."""
    if stride is None:
        return np.linspace(0, g, VIEWS).round().astype(int)
    prepared = np.arange(0, g + 1, stride)
    return prepared[np.linspace(0, len(prepared) - 1, MAX_VIEWS).round().astype(int)] if len(prepared) > MAX_VIEWS else prepared


def to_view(rgb, depth, K):
    """A frame as a grounding view, as the Replica benchmark bundles build one: centre crop to 4:3 (the RGB returned
    at full resolution), depth resized to 448 x 336 (nearest, as detectron2's ResizeTransform) and K (float32) to match."""
    h, w = depth.shape
    assert rgb.shape[:2] == (h, w), (rgb.shape, depth.shape)
    crop_w = int(np.ceil(h * 4 / 3 / 2) * 2)
    x0 = (w - crop_w) // 2
    depth = torch.from_numpy(np.ascontiguousarray(depth[:, x0:x0 + crop_w]))[None, None]
    K = K.copy()
    K[0, 2] -= x0
    K[0] *= VIEW_W / crop_w
    K[1] *= VIEW_H / h
    return np.ascontiguousarray(rgb[:, x0:x0 + crop_w]), F.interpolate(depth, (VIEW_H, VIEW_W), mode='nearest')[0, 0], K


def load_sequence(path):
    """Frame paths, depth scale, K (float32, full resolution) and camera-to-world pose (OpenCV axes) per frame, mesh
    vertices and colours, and its triangles ('faces') if the mesh has any; ARKitScenes also the time of each frame in s
    ('times', from the frame names; Replica has none). Qwen-3D env (plyfile, scipy)."""
    from plyfile import PlyData
    from scipy.spatial import cKDTree

    arkit = (path / 'lowres_wide.traj').exists()
    ply = PlyData.read(path / f'{path.name}_3dod_mesh.ply' if arkit else path.parent / f'{path.name}_mesh.ply')
    vertex = ply['vertex']
    seq = {'coords': np.column_stack([vertex[k] for k in 'xyz']).astype(np.float32),
           'color': np.column_stack([vertex[k] for k in ('red', 'green', 'blue')]).astype(np.float32)}
    if 'face' in {e.name for e in ply.elements}:  # for sam_guided_grounding.py's snapping
        seq['faces'] = np.stack(ply['face']['vertex_indices']).astype(np.int64)
    if not arkit:
        cam = json.loads((path.parent / 'cam_params.json').read_text())['camera']
        poses = np.loadtxt(path / 'traj.txt').reshape(-1, 4, 4).astype(np.float32)
        K = np.array([[cam['fx'], 0, cam['cx']], [0, cam['fy'], cam['cy']], [0, 0, 1]], np.float32)
        return seq | {'rgb': [str(path / 'results' / f'frame{i:06d}.jpg') for i in range(len(poses))],
                      'depth': [str(path / 'results' / f'depth{i:06d}.png') for i in range(len(poses))],
                      'scale': cam['scale'], 'K': np.repeat(K[None], len(poses), 0), 'poses': poses}
    traj = np.loadtxt(path / 'lowres_wide.traj')  # timestamp, axis-angle, translation: world to camera
    tree = cKDTree(seq['coords'])
    seq |= {'rgb': [], 'depth': [], 'scale': 1000.0, 'K': [], 'poses': [], 'times': []}
    for image in sorted((path / 'lowres_wide').glob('*.png'), key=lambda p: float(p.stem.split('_')[1])):
        stamp = float(image.stem.split('_')[1])
        row = np.abs(traj[:, 0] - stamp).argmin()
        depth, pincam = path / 'lowres_depth' / image.name, path / 'lowres_wide_intrinsics' / f'{image.stem}.pincam'
        if abs(traj[row, 0] - stamp) >= 0.002 or not (depth.exists() and pincam.exists()):
            continue
        world_to_camera = np.eye(4)
        world_to_camera[:3, :3], world_to_camera[:3, 3] = cv2.Rodrigues(traj[row, 1:4])[0], traj[row, 4:7]
        pose = np.linalg.inv(world_to_camera)
        _, _, fx, fy, cx, cy = np.loadtxt(pincam)
        z = cv2.imread(str(depth), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
        v, u = np.nonzero(z > 0)
        points = (np.column_stack([(u - cx) * z[v, u] / fx, (v - cy) * z[v, u] / fy, z[v, u]])[::25] @ pose[:3, :3].T + pose[:3, 3])
        if np.median(tree.query(points)[0]) > 0.03:  # an ARKit pose glitch: the depth misses the mesh
            continue
        seq['rgb'].append(str(image))
        seq['depth'].append(str(depth))
        seq['K'].append(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32))
        seq['poses'].append(pose.astype(np.float32))
        seq['times'].append(stamp)
    return seq | {'K': np.stack(seq['K']), 'poses': np.stack(seq['poses']), 'times': np.array(seq['times'])}


def overlay(rgb, mask, text):
    picture = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    picture[mask] = picture[mask] // 2 + TINT // 2
    scale = max(0.4, picture.shape[1] / 1000)
    for colour, thickness in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(picture, text, (8, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                    max(1, round(thickness * scale)), cv2.LINE_AA)
    return picture
