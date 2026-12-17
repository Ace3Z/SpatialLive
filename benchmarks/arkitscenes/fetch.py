"""Downloads the ARKitScenes validation scenes of the Locate 3D ARKitScenes annotations from Apple, keeping what Locate 3D's
own loader (locate3d_data/arkitscenes_dataset.py) reads: the natsorted lowres_wide PNGs [::30] whose lowres_depth exists,
their depth and .pincam intrinsics, lowres_wide.traj, <id>_3dod_mesh.ply and <id>_3dod_annotation.json. Also writes
names_all.txt (the full natsorted lowres_wide list: convert.py numbers the frames by it) and DONE; the zips are deleted.

    python fetch.py VAL_ARKITSCENES_JSON OUT [--jobs 8] [--stage DIR]       (qwen3d environment: natsort; needs curl)

OUT/<id>/ per scene; a scene with DONE is skipped. --stage: where the zips are downloaded (default OUT/.stage).
"""
import argparse
import json
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from natsort import natsorted

URL = 'https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/Validation/{}/{}'
SKIP = 30  # ARKitScenesDataset.frame_skip


def fetch(vid, out, stage):
    dst, tmp = out / vid, stage / vid
    if (dst / 'DONE').exists():
        return
    tmp.mkdir(parents=True, exist_ok=True)
    files = ['lowres_wide.zip', 'lowres_depth.zip', 'lowres_wide_intrinsics.zip', 'lowres_wide.traj',
             f'{vid}_3dod_mesh.ply', f'{vid}_3dod_annotation.json']
    for f in files:
        if not (tmp / f).exists():
            subprocess.run(['curl', '-sS', '--fail', '--retry', '5', '-o', str(tmp / (f + '.part')), URL.format(vid, f)], check=True)
            (tmp / (f + '.part')).rename(tmp / f)
    zw, zd, zi = (zipfile.ZipFile(tmp / f) for f in files[:3])
    pngs = natsorted(n for n in zw.namelist() if n.endswith('.png'))
    depth = set(zd.namelist())
    sel = [n for n in pngs[::SKIP] if n.replace('lowres_wide', 'lowres_depth') in depth]
    assert sel, vid
    intr = set(zi.namelist())
    dst.mkdir(parents=True, exist_ok=True)
    for n in sel:
        zw.extract(n, dst)
        zd.extract(n.replace('lowres_wide', 'lowres_depth'), dst)
        p = n.replace('lowres_wide', 'lowres_wide_intrinsics').replace('.png', '.pincam')
        if p in intr:
            zi.extract(p, dst)
    for f in files[3:]:
        (dst / f).write_bytes((tmp / f).read_bytes())
    (dst / 'names_all.txt').write_text('\n'.join(pngs) + '\n')
    assert len(list((dst / 'lowres_wide').glob('*.png'))) == len(sel)
    (dst / 'DONE').write_text(f'{len(pngs)} lowres_wide, {len(sel)} kept\n')
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    print(vid, len(pngs), len(sel), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json', type=Path, help="Locate 3D's val_arkitscenes.json")
    ap.add_argument('out', type=Path)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--stage', type=Path)
    a = ap.parse_args()
    ids = sorted({e['scene_id'] for e in json.loads(a.json.read_text())})
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(lambda vid: fetch(vid, a.out, a.stage or a.out / '.stage'), ids))


if __name__ == '__main__':
    main()
