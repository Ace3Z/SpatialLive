"""The live walks: each ScanNet++ scene's iPhone video at 30 fps (every 2nd frame) at 640 x 480, RGB bilinear (JPEG quality
95), depth nearest from 256 x 192 (uint16 mm), with each frame's aligned pose and K (scaled from 1920 x 1440).
RGB: the release's iphone/rgb/ JPEGs, else extracted from iphone/rgb.mkv with ffmpeg (-q:v 1, as Qwen-3D's
prepare_iphone_data.py) into a temporary folder; depth: iphone/depth.bin, read as prepare_iphone_data.py reads it.

    python prepare_walks.py SCANNETPP_DATA WALKS SCENE [SCENE ...] [--ffmpeg ffmpeg]     (any env with numpy, Pillow, lz4)

SCANNETPP_DATA: the release's data/ folder. Writes WALKS/<scene>/{rgb/<k>.jpg, depth/<k>.png, poses.npy, K.npy}, k = 000000...
"""
import argparse
import json
import subprocess
import tempfile
import zlib
from pathlib import Path

import lz4.block
import numpy as np
from PIL import Image

IN_SIZE, OUT_SIZE = (1920, 1440), (640, 480)


def depth_frames(path, h=192, w=256):
    """prepare_iphone_data.extract_depth: global zlib, else per-frame (4-byte size) lz4 / zlib; uint16 mm."""
    data = open(path, 'rb').read()
    try:
        d = np.frombuffer(zlib.decompress(data, wbits=-zlib.MAX_WBITS), np.float32).reshape(-1, h, w)
        return [(x * 1000).astype(np.uint16) for x in d]
    except Exception:  # noqa: BLE001
        pass
    out, pos = [], 0
    while pos < len(data):
        size = int.from_bytes(data[pos:pos + 4], 'little')
        chunk = data[pos + 4:pos + 4 + size]
        pos += 4 + size
        try:
            out.append(np.frombuffer(lz4.block.decompress(chunk, uncompressed_size=h * w * 2), np.uint16).reshape(h, w))
        except Exception:  # noqa: BLE001
            out.append((np.frombuffer(zlib.decompress(chunk, wbits=-zlib.MAX_WBITS), np.float32).reshape(h, w) * 1000).astype(np.uint16))
    return out


def walk(iphone, out, ffmpeg, tmp):
    rtk = json.loads((iphone / 'pose_intrinsic_imu.json').read_text())
    keys = sorted(rtk)  # zero-padded frame_NNNNNN: sorted == natsorted
    files = sorted((iphone / 'rgb').glob('*.jpg')) if (iphone / 'rgb').exists() else []
    if not files:
        subprocess.run([ffmpeg, '-loglevel', 'error', '-i', str(iphone / 'rgb.mkv'), '-start_number', '0', '-q:v', '1',
                        str(Path(tmp) / 'frame_%06d.jpg')], check=True)
        files = sorted(Path(tmp).glob('frame_*.jpg'))
    depths = depth_frames(iphone / 'depth.bin')
    assert len(keys) == len(files) == len(depths) and [f.stem for f in files] == keys, (len(keys), len(files), len(depths))
    (out / 'rgb').mkdir(parents=True, exist_ok=True)
    (out / 'depth').mkdir(exist_ok=True)
    poses, Ks = [], []
    for k, i in enumerate(range(0, len(keys), 2)):
        Image.open(files[i]).resize(OUT_SIZE, Image.BILINEAR).save(out / 'rgb' / f'{k:06d}.jpg', quality=95)
        Image.fromarray(np.array(Image.fromarray(depths[i]).resize(OUT_SIZE, Image.NEAREST)).astype(np.uint16)).save(out / 'depth' / f'{k:06d}.png')
        K = np.array(rtk[keys[i]]['intrinsic'], dtype=np.float64)
        K[0, :] *= OUT_SIZE[0] / IN_SIZE[0]
        K[1, :] *= OUT_SIZE[1] / IN_SIZE[1]
        poses.append(rtk[keys[i]]['aligned_pose'])
        Ks.append(K)
    np.save(out / 'poses.npy', np.array(poses, np.float32))
    np.save(out / 'K.npy', np.array(Ks, np.float32))
    print(out.name, len(Ks), 'frames', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('scannetpp', type=Path, help="ScanNet++'s data/ folder")
    ap.add_argument('walks', type=Path)
    ap.add_argument('scenes', nargs='+')
    ap.add_argument('--ffmpeg', default='ffmpeg')
    a = ap.parse_args()
    for scene in a.scenes:
        with tempfile.TemporaryDirectory() as tmp:
            walk(a.scannetpp / scene / 'iphone', a.walks / scene, a.ffmpeg, tmp)


if __name__ == '__main__':
    main()
