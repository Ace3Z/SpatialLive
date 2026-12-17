"""Shared by the benchmark scripts: the repository's code on sys.path, the files of a data root in the layout Qwen-3D
prepares ScanNet++ in (ARKitScenes after arkitscenes/convert.py), the top 5 that capture.py records, the main ScanNet++
set, and a PLY reader for the SAM 3 environment (which has no plyfile).

A data root holds SEMSEG_100k/scannetpp_frames/<scene>/{color,depth,pose,intrinsic}/<i>.*, SEMSEG_100k/scannetpp_val.coco.json,
mask3d_processed/scannetpp/validation/<scene>.npy (points: xyz, rgb, normal, segment, label, instance),
mask3d_processed/scannetpp/validation_database.yaml (raw_filepath: the scene's mesh) and locate3d/val_scannetpp.json
(the Locate 3D annotations).

    python common.py DATA SCANNETPP_DATA      prints the scenes of the main ScanNet++ set (main_scenes)
"""
import glob
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent / 'qwen3d_turbo'
sys.path[:0] = [str(REPO / 'tools'), str(REPO)]  # tools/ first: a site-packages "tools" would shadow it


def frames_dir(data, scene):
    return Path(data) / 'SEMSEG_100k' / 'scannetpp_frames' / scene


def points(data, scene):
    """The scene's points as Qwen-3D's preprocessing wrote them (memory-mapped)."""
    return np.load(Path(data) / 'mask3d_processed' / 'scannetpp' / 'validation' / f'{scene}.npy', mmap_mode='r')


@lru_cache(maxsize=None)
def _meshes(data):
    import yaml
    with open(Path(data) / 'mask3d_processed' / 'scannetpp' / 'validation_database.yaml') as f:
        return {Path(x['raw_filepath']).parts[-3]: x['raw_filepath'] for x in yaml.safe_load(f)}


def mesh_path(data, scene):
    """The mesh Qwen-3D's preprocessing points to (raw_filepath, .../<scene>/scans/mesh_aligned_0.05.ply)."""
    return Path(_meshes(str(data))[scene])


def annotations(data):
    return json.loads((Path(data) / 'locate3d' / 'val_scannetpp.json').read_text())


def main_scenes(l3dd, scannetpp):
    """The ScanNet++ scenes of the Locate 3D annotations whose annotation version is the one Locate 3D was built on: in each,
    every expression's target id carries Locate 3D's label (kept in its entity names, '66_copier') in the scene's
    scans/segments_anno.json (case, spaces and underscores ignored). Locate 3D val on ScanNet++ v2: 21 of 50 scenes,
    1,931 expressions. scannetpp: the release's data/ folder."""
    norm = lambda s: s.strip().lower().replace(' ', '').replace('_', '')  # noqa: E731
    by_scene = defaultdict(list)
    for e in l3dd:
        by_scene[e['scene_id']].append(e)
    out = []
    for scene, exprs in sorted(by_scene.items()):
        f = Path(scannetpp) / scene / 'scans' / 'segments_anno.json'
        label = {g['objectId']: g['label'] for g in json.loads(f.read_text())['segGroups']} if f.exists() else {}

        def agrees(e):
            names = {int(n.split('_', 1)[0]): n.split('_', 1)[1] for _, ns in e['entities'] for n in ns}
            a, b = names.get(e['object_id']), label.get(e['object_id'])
            return a is not None and b is not None and norm(a) == norm(b)
        if all(agrees(e) for e in exprs):
            out.append(scene)
    return out


def unique_targets(l3dd, scannetpp):
    """{json_index: objectId} of the expressions whose target label occurs once in the scene's scans/segments_anno.json:
    Locate 3D's label of the target id (kept in its entity names, '66_copier'), compared as in main_scenes; the objectId
    is the one object with that label. Expressions without such a label are left out. In the main set that object is the
    target itself (the paper's unique targets, Tab. 2); in the other scenes it is the object scored instead of Locate 3D's
    id (1,203 expressions, of which 1,198 are scored)."""
    norm = lambda s: s.strip().lower().replace(' ', '').replace('_', '')  # noqa: E731
    out, labels = {}, {}
    for j, e in enumerate(l3dd):
        s = e['scene_id']
        if s not in labels:
            f = Path(scannetpp) / s / 'scans' / 'segments_anno.json'
            label = {g['objectId']: g['label'] for g in json.loads(f.read_text())['segGroups']} if f.exists() else {}
            labels[s] = defaultdict(list)
            for i, v in label.items():
                labels[s][norm(v)].append(i)
        names = {int(n.split('_', 1)[0]): n.split('_', 1)[1] for _, ns in e['entities'] for n in ns}
        name = names.get(e['object_id'])
        if name is not None and len(labels[s].get(norm(name), [])) == 1:
            out[j] = labels[s][norm(name)][0]
    return out


def top5(d, scene=None):
    """{json_index: record} that capture.py wrote to d, of the finished runs (DONE_<tag>); a record's top5_packed holds the
    5 masks on its KNN subset (np.packbits, n_subset bits each, row 0 = Qwen-3D's answer)."""
    out = {}
    for qf in sorted(glob.glob(f'{d}/queries_*.jsonl')):
        tag = Path(qf).stem[len('queries_'):]
        if not Path(f'{d}/DONE_{tag}').exists():
            continue
        rows = [json.loads(x) for x in open(f'{d}/rows_{tag}.jsonl')]
        recs = [json.loads(x) for x in open(qf)]
        assert len(rows) == len(recs), qf
        chunks = {}
        for row, rec in zip(rows, recs):
            assert str(row['row']['scan_id']) == rec['scene'], (row['row']['scan_id'], rec['scene'])
            if scene is not None and rec['scene'] != scene:
                continue
            c = rec['k'] // 200
            if c not in chunks:
                chunks[c] = np.load(f'{d}/masks/{tag}_{c:04d}.npz')
            rec['top5_packed'] = chunks[c][f"k{rec['k']}"]
            out[row['json_index']] = rec
    return out


def subset(d, scene, md5):
    """Qwen-3D's KNN subset of a query (bool over the scene's points) and the instance ids on it."""
    return np.load(f'{d}/idxs/{scene}_{md5}.npy'), np.load(f'{d}/scenes_gt/{scene}_{md5}.npy')


TYPES = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'uchar': 'u1', 'uint8': 'u1', 'char': 'i1', 'int8': 'i1', 'short': 'i2',
         'ushort': 'u2', 'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4', 'uint16': 'u2', 'int16': 'i2'}


def read_ply(path):
    """Binary little-endian PLY: {'vertex': structured array, 'faces': int64 [F, k] or None (faces of one fixed size)}."""
    with open(path, 'rb') as f:
        assert f.readline().strip() == b'ply'
        elements, cur = [], None
        while True:
            line = f.readline().decode().strip()
            if line.startswith('format'):
                assert 'binary_little_endian' in line, line
            elif line.startswith('element'):
                _, name, n = line.split()
                cur = [name, int(n), []]
                elements.append(cur)
            elif line.startswith('property'):
                cur[2].append(line.split()[1:])
            elif line == 'end_header':
                break
        out = {'faces': None}
        for name, n, props in elements:
            if name == 'vertex':
                dt = np.dtype([(p[1], '<' + TYPES[p[0]]) for p in props])
                out['vertex'] = np.frombuffer(f.read(n * dt.itemsize), dt, count=n)
            elif name == 'face':
                (_, ct, it, _), *rest = props
                first = np.frombuffer(f.read(np.dtype(TYPES[ct]).itemsize), TYPES[ct])[0]
                f.seek(-np.dtype(TYPES[ct]).itemsize, 1)
                extra = [(p[1], '<' + TYPES[p[0]]) for p in rest]
                dt = np.dtype([('c', '<' + TYPES[ct]), ('v', '<' + TYPES[it], (int(first),))] + extra)
                arr = np.frombuffer(f.read(n * dt.itemsize), dt, count=n)
                assert (arr['c'] == first).all(), 'mixed face sizes'
                out['faces'] = arr['v'].astype(np.int64)
    return out


if __name__ == '__main__':
    print(' '.join(main_scenes(annotations(sys.argv[1]), sys.argv[2])))
