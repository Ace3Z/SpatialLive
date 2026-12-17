"""Qwen-3D's own evaluation (train.py --eval-only, its arguments after this script's name) with capture.py installed and the
prepared scene reused between consecutive queries of one scene (model.prepare_scene, as tools/online_grounding.py uses
it): the visual inputs are reused only when they equal the prepared ones (torch.equal), so the outputs are those of a
plain forward. Started by qwen3d_top5.sh. qwen3d env, one GPU.
QWEN3D_CODE (env, check_original.sh): another Qwen-3D checkout to run instead of qwen3d_turbo, such as the original
release, with the plain forward per query (no reuse) and our determinism switch (qwen3d/utils/determinism.enable, applied
the same way: when the model is built).
"""
import os
import random
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402,F401  (the repository on sys.path)
import capture  # noqa: E402

OTHER = bool(os.environ.get('QWEN3D_CODE'))
CODE = Path(os.environ['QWEN3D_CODE']).resolve() if OTHER else common.REPO
if OTHER:
    sys.path.insert(0, str(CODE))
os.chdir(CODE)
capture.install()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import qwen3d.model as M  # noqa: E402

VIS = ('images', 'qwen_pixel_values', 'qwen_grid_thw', 'qwen_fcs', 'new_h', 'new_w')
orig = M.Qwen3D.forward
st = {'scene': None, 'batch': None}


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b.to(a.device))
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def forward(self, batched_inputs):
    if self.training:
        return orig(self, batched_inputs)
    s, prev = batched_inputs[0], st['batch']
    if prev is not None and st['scene'] == s['file_name'] and all(same(prev[0].get(k), s.get(k)) for k in VIS):
        req = dict(s)
        req.update({k: prev[0][k] for k in VIS if k in prev[0]})
        req['_prepared_visual_scene'] = prev[0]['_prepared_visual_scene']
        req['_prepared_visual_scene'].validate(self, req)  # raises if the cached state no longer fits
        batch = [req]
    else:
        prev = st['batch'] = None  # free the previous scene before preparing this one
        st['batch'] = batch = self.prepare_scene(batched_inputs)
        st['scene'] = s['file_name']
    return orig(self, batch)


def from_config(cls, cfg):
    """qwen3d/utils/determinism.enable(cfg.SEED if cfg.SEED >= 0 else 0), then the code's own from_config."""
    seed = cfg.SEED if cfg.SEED >= 0 else 0
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return orig_from_config(cls, cfg)


if OTHER:
    orig_from_config = M.Qwen3D.from_config.__func__
    M.Qwen3D.from_config = classmethod(from_config)
else:
    M.Qwen3D.forward = forward
sys.argv = [str(CODE / 'train.py')] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
