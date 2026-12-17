"""Locate 3D's ARKitScenes val in the layout Qwen-3D reads ScanNet++ in (a data root of common.py), so that Qwen-3D's own
Locate 3D evaluation runs on it unchanged (Qwen-3D has no ARKitScenes loader).

    python convert.py VAL_ARKITSCENES_JSON RAW OUT --locate3d LOCATE3D_DATA_DIR      (qwen3d environment, CPU)

RAW: fetch.py's output; LOCATE3D_DATA_DIR: locate3d_data/ of a clone of github.com/facebookresearch/locate-3d (its
data_utils.py is imported unchanged). Scenes already converted are skipped.
Frames exactly as Locate 3D's loader makes them: images and depth by its get_image_from_path / get_depth_image_from_path,
K from the .pincam, poses interpolated from lowres_wide.traj at the image times, turned upright by its
infer_sky_direction_from_poses + rotate_frames_90_degrees_clockwise_about_camera_z. Written as Qwen-3D's ScanNet++
preparation writes frames: <scene>/{color/<i>.jpg, depth/<i>.png (uint16 mm), pose/<i>.txt (camera to world),
intrinsic/<i>.txt (4 x 4)}, i = the frame's index in names_all.txt, on a 640 x 480 canvas because Qwen-3D's ScanNet++
intrinsics loader assumes 640 x 480: landscape frames scaled x2.5; upright portrait frames (192 x 256) scaled x1.875 to
360 x 480 and centred between black bars (depth 0), cx shifted by the bar. RGB bilinear, depth nearest. meta.json: share
of mesh vertices whose projection agrees with the frame's depth within 5 cm.
Points (Qwen-3D's mask3d_processed columns): the <id>_3dod_mesh.ply vertices and colours, normal (1, 1, 1), segment = own
index, label, instance. The ground truth is a box per entity, and one object's boxes differ between sentences, so each
sentence j is its own pseudo-scene "<scene>__<j>" (frames: a link to the scene's): instance = the entity whose box holds
the point (smallest box wins), label LABEL. Then validation_database.yaml (raw_filepath: meshes/<pseudo>/scans/
mesh_aligned_0.05.ply, a link to the 3DOD mesh, since Qwen-3D names the scene by that path), locate3d/val_scannetpp.json
(the annotations with the pseudo-scene ids) and SEMSEG_100k/scannetpp_val.coco.json (as Qwen-3D's scannetpp2coco.py).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from natsort import natsorted
from PIL import Image
from plyfile import PlyData

H0, W0, LABEL = 192, 256, 12  # LABEL: a class Qwen-3D's ScanNet++ preprocessing keeps
ROT = {'UP': 0, 'DOWN': 2, 'LEFT': 3, 'RIGHT': 1}


def pseudo(L3, j):
    return f"{L3[j]['scene_id']}__{j:03d}"


def frames(d):
    from data_utils import (get_depth_image_from_path, get_image_from_path, infer_sky_direction_from_poses,
                            interpolate_camera_poses, intrinsic_array_to_matrix,
                            rotate_frames_90_degrees_clockwise_about_camera_z, six_dim_pose_to_transform)
    names = natsorted(str(p) for p in (d / 'lowres_wide').glob('*.png'))
    order = {Path(n).name: i for i, n in enumerate((d / 'names_all.txt').read_text().split())}
    idx = [order['lowres_wide/' + Path(n).name] if 'lowres_wide/' + Path(n).name in order else order[Path(n).name] for n in names]
    imgs = torch.stack([get_image_from_path(n, height=H0, width=W0) for n in names])
    deps = torch.stack([get_depth_image_from_path(Path(n.replace('lowres_wide', 'lowres_depth')), height=H0, width=W0,
                                                  scale_factor=0.001) for n in names])
    Ks = torch.stack([torch.from_numpy(intrinsic_array_to_matrix(np.loadtxt(
        n.replace('lowres_wide', 'lowres_wide_intrinsics').replace('.png', '.pincam')))) for n in names]).float()
    ts = [float(Path(n).stem.split('_')[-1]) for n in names]
    traj = np.loadtxt(d / 'lowres_wide.traj')
    poses = interpolate_camera_poses(traj[:, 0], np.stack([six_dim_pose_to_transform(p) for p in traj[:, 1:]]),
                                     np.clip(ts, traj[:, 0].min(), traj[:, 0].max()))
    sky = infer_sky_direction_from_poses(poses)
    imgs, deps, poses, Ks = rotate_frames_90_degrees_clockwise_about_camera_z(
        imgs, deps, torch.from_numpy(poses).float(), Ks, imgs.shape[3], imgs.shape[2], k=ROT[sky])
    return idx, imgs, deps, poses.numpy().astype(np.float64), Ks.numpy().astype(np.float64), sky


def write_scene(L3, raw, root, scene):
    fr, mp = root / 'SEMSEG_100k' / 'scannetpp_frames', root / 'mask3d_processed' / 'scannetpp'
    idx, imgs, deps, poses, Ks, sky = frames(raw / scene)
    out = fr / scene
    for sub in ('color', 'depth', 'pose', 'intrinsic'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    v = PlyData.read(raw / scene / f'{scene}_3dod_mesh.ply')['vertex']
    coords = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float32)
    colors = np.stack([v['red'], v['green'], v['blue']], 1).astype(np.float32)
    sub_pts = coords[::50].astype(np.float64)
    checks = []
    for i, img, dep, pose, K in zip(idx, imgs, deps, poses, Ks):
        h, w = dep.shape
        s = 480 / h  # 2.5 for 256 x 192, 1.875 for an upright 192 x 256
        inner = (round(w * s), 480)
        pad = (640 - inner[0]) // 2
        rgb = (img.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        canvas = np.zeros((480, 640, 3), np.uint8)
        canvas[:, pad:pad + inner[0]] = np.array(Image.fromarray(rgb).resize(inner, Image.BILINEAR))
        Image.fromarray(canvas).save(out / 'color' / f'{i}.jpg')
        dmm = (dep.numpy() * 1000).round().clip(0, 65535).astype(np.uint16)
        dbig = np.zeros((480, 640), np.uint16)
        dbig[:, pad:pad + inner[0]] = np.array(Image.fromarray(dmm).resize(inner, Image.NEAREST))
        Image.fromarray(dbig).save(out / 'depth' / f'{i}.png')
        K4 = np.eye(4)
        K4[:3, :3] = K
        K4[0, :3] *= inner[0] / w
        K4[1, :3] *= inner[1] / h
        K4[0, 2] += pad
        for name, M in (('pose', pose), ('intrinsic', K4)):
            with open(out / name / f'{i}.txt', 'w') as f:
                for row in M:
                    f.write(''.join(str(x) + ' ' for x in row) + '\n')
        cam = (sub_pts - pose[:3, 3]) @ pose[:3, :3]
        z = cam[:, 2]
        ok = z > 0.1
        u = np.round(cam[ok, 0] / z[ok] * K4[0, 0] + K4[0, 2]).astype(int)
        vv = np.round(cam[ok, 1] / z[ok] * K4[1, 1] + K4[1, 2]).astype(int)
        inside = (u >= 0) & (u < 640) & (vv >= 0) & (vv < 480)
        dd = dbig[vv[inside], u[inside]] / 1000.0
        zz = z[ok][inside]
        valid = dd > 0
        checks.append(float(np.mean(np.abs(dd[valid] - zz[valid]) < 0.05)) if valid.any() else float('nan'))
    meta = {'scene': scene, 'prepared': len(idx), 'sky': sky, 'inner': list(inner), 'pad_x': pad, 'points': len(coords),
            'depth_agree_5cm_median': float(np.nanmedian(checks)), 'depth_agree_5cm_min': float(np.nanmin(checks))}
    (out / 'meta.json').write_text(json.dumps(meta))
    base = []
    for j in [j for j, e in enumerate(L3) if e['scene_id'] == scene]:
        e, p = L3[j], pseudo(L3, j)
        if not (fr / p).exists():
            (fr / p).symlink_to(scene)
        boxes = np.array(e['gt_boxes'], np.float64)
        inst = np.full(len(coords), -1.0)
        best = np.full(len(coords), np.inf)
        for b, box in enumerate(boxes):  # box = [[xmin, xmax], [ymin, ymax], [zmin, zmax]]; smallest box wins
            inb = np.all((coords >= box[:, 0]) & (coords <= box[:, 1]), axis=1)
            vol = float(np.prod(box[:, 1] - box[:, 0]))
            take = inb & (vol < best)
            inst[take], best[take] = b, vol
        label = np.where(inst >= 0, LABEL, 0).astype(np.float64)
        pts = np.hstack((coords, colors, np.ones_like(coords), np.arange(len(coords))[:, None], label[:, None], inst[:, None]))
        (mp / 'validation').mkdir(parents=True, exist_ok=True)
        (mp / 'instance_gt' / 'validation').mkdir(parents=True, exist_ok=True)
        np.save(mp / 'validation' / f'{p}.npy', pts.astype(np.float32))
        np.savetxt(mp / 'instance_gt' / 'validation' / f'{p}.txt', (label * 1000 + inst + 1).astype(np.int32), fmt='%d')
        link = root / 'meshes' / p / 'scans' / 'mesh_aligned_0.05.ply'
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to((raw / scene / f'{scene}_3dod_mesh.ply').resolve())
        base.append({'filepath': str(mp / 'validation' / f'{p}.npy'), 'scene': p, 'sub_scene': '', 'raw_filepath': str(link),
                     'file_len': len(coords), 'instance_gt_filepath': str(mp / 'instance_gt' / 'validation' / f'{p}.txt'),
                     'color_mean': [float((colors[:, c] / 255).mean()) for c in range(3)],
                     'color_std': [float(((colors[:, c] / 255) ** 2).mean()) for c in range(3)]})
    (out / 'database.json').write_text(json.dumps(base))
    print(scene, meta, flush=True)


def finish(L3, root):
    from qwen3d.global_vars import NAME_MAP_SCANNETPP
    fr = root / 'SEMSEG_100k' / 'scannetpp_frames'
    base = []
    for scene in natsorted({e['scene_id'] for e in L3}):
        base += json.loads((fr / scene / 'database.json').read_text())
    with open(root / 'mask3d_processed' / 'scannetpp' / 'validation_database.yaml', 'w') as f:
        yaml.safe_dump(base, f)
    (root / 'locate3d').mkdir(parents=True, exist_ok=True)
    (root / 'locate3d' / 'val_scannetpp.json').write_text(json.dumps([{**e, 'scene_id': pseudo(L3, j)} for j, e in enumerate(L3)]))
    coco = {'info': {}, 'licenses': [{'id': 1, 'name': 'Attribution-NonCommercial-ShareAlike License',
                                      'url': 'http://creativecommons.org/licenses/by-nc-sa/2.0/'}],
            'categories': [{'id': k, 'name': v, 'supercategory': 'nyu40'} for k, v in NAME_MAP_SCANNETPP.items()],
            'images': [], 'depths': [], 'poses': [], 'intrinsics': []}
    n = 0
    for j in range(len(L3)):  # scannetpp2coco.convert_scannet_to_coco: every frame of every listed scene, 640 x 480
        p = pseudo(L3, j)
        for name in sorted(os.listdir(fr / p / 'color')):
            n += 1
            i = name.split('.')[0]
            for key, sub, ext in (('images', 'color', 'jpg'), ('depths', 'depth', 'png'), ('poses', 'pose', 'txt'), ('intrinsics', 'intrinsic', 'txt')):
                coco[key].append({'id': n, 'file_name': f'{p}/{sub}/{i}.{ext}', 'width': 640, 'height': 480, 'date_captured': '',
                                  'license': 1, 'coco_url': '', 'flickr_url': ''})
    (root / 'SEMSEG_100k' / 'scannetpp_val.coco.json').write_text(json.dumps(coco))
    print(len(base), 'pseudo-scenes,', n, 'frames')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json', type=Path, help="Locate 3D's val_arkitscenes.json")
    ap.add_argument('raw', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--locate3d', type=Path, required=True, help="locate3d_data/ of Locate 3D's repository (data_utils.py)")
    a = ap.parse_args()
    sys.path[:0] = [str(a.locate3d), str(Path(__file__).resolve().parents[2] / 'qwen3d_turbo')]
    L3 = json.loads(a.json.read_text())
    out = a.out.resolve()
    for scene in natsorted({e['scene_id'] for e in L3}):
        if not (out / 'SEMSEG_100k' / 'scannetpp_frames' / scene / 'database.json').exists():
            write_scene(L3, a.raw, out, scene)
    finish(L3, out)


if __name__ == '__main__':
    main()
