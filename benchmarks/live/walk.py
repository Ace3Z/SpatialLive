"""A live walk (prepare_walks.py, export_gt.py) as the live scripts read it: frame k arrives k / 30 s after frame 0."""
from pathlib import Path

import cv2
import numpy as np

FPS = 30


class Walk:
    def __init__(self, path):
        self.dir = Path(path)
        self.K = np.load(self.dir / 'K.npy').astype(np.float32)  # one K per frame
        self.poses = np.load(self.dir / 'poses.npy').astype(np.float32)  # camera to world, OpenCV axes
        self.n = len(self.poses)
        self.arrival = np.arange(self.n) / FPS

    def t(self, k, q):
        """When frame k arrives, in s after frame q."""
        return float(self.arrival[k] - self.arrival[q])

    def newest(self, q, t):
        """The newest frame arrived t s after frame q."""
        return int(np.searchsorted(self.arrival, self.arrival[q] + t + 1e-9, side='right') - 1)

    def rgb(self, i):
        return cv2.cvtColor(cv2.imread(str(self.dir / 'rgb' / f'{i:06d}.jpg')), cv2.COLOR_BGR2RGB)

    def depth(self, i):
        return cv2.imread(str(self.dir / 'depth' / f'{i:06d}.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0

    def inst(self, i):
        return cv2.imread(str(self.dir / 'inst' / f'{i:06d}.png'), cv2.IMREAD_UNCHANGED)

    def mesh(self):
        return dict(np.load(self.dir / 'mesh.npz')) | {'seg': np.load(self.dir / 'segments.npy')}
