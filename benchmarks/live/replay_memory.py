"""The memory ablation of the live benchmark: SpatialLive's runs (run.py) replayed with EdgeTAM's default memory
(tools/track_edgetam.Tracker(default_memory=True)) in place of our memory policy, at equal step times.

    python replay_memory.py QUESTIONS WALKS RUNS OUT [--scenes a,b] [--limit N] [--ours]     (SAM 3 environment, one GPU)

Per question: stream F of RUNS/<scene>/<qid>.pkl.gz gives the start mask (its first mask), the frames (question to window
end) and the step times. EdgeTAM runs from that mask on those frames with its default memory, and each answer is given F's
step time and F's start time (run.stream), so that only the memory differs. A question without a start mask stays empty.
Runs from the same start mask on the same frames are computed once. Writes OUT/<scene>/<qid>.pkl.gz with stream 'FVMt'
(F's grounding time and info), scored by live/score.py --stream FVMt. --ours replays with our policy instead, as stream
'F' (a check: it gives back F's masks).
"""
import argparse
import gzip
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from pycocotools import mask as mask_util

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import stream, track  # noqa: E402  (puts the repository's tools/ on sys.path)
from track_edgetam import Tracker  # noqa: E402
from walk import Walk  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('questions', type=Path)
    ap.add_argument('walks', type=Path)
    ap.add_argument('runs', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--scenes', default='', help='comma list (default: every scene of QUESTIONS)')
    ap.add_argument('--limit', type=int, default=0, help='first N questions per scene (a sample)')
    ap.add_argument('--ours', action='store_true', help='our memory policy instead (gives back F)')
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    qs = json.loads(a.questions.read_text())
    log = lambda msg: print(f'{time.strftime("%H:%M:%S")} {msg}', flush=True)  # noqa: E731
    tracker, name = Tracker(default_memory=not a.ours), 'F' if a.ours else 'FVMt'
    for seq in sorted({x['seq'] for x in qs if not a.scenes or x['seq'] in a.scenes.split(',')}):
        group = sorted((x for x in qs if x['seq'] == seq), key=lambda x: (x['frame'], x['qid']))
        group = group[:a.limit] if a.limit else group
        ctx = SimpleNamespace(walk=Walk(a.walks / seq), tracker=tracker, note=log)
        (a.out / seq).mkdir(parents=True, exist_ok=True)
        runs = {}
        for qu in group:
            data = pickle.load(gzip.open(a.runs / seq / f"{qu['qid']}.pkl.gz"))
            q, end, F = data['q'], data['end'], data['streams']['F']
            if not len(F['src']):
                st = {'src': np.zeros(0, np.int32), 'ready': np.zeros(0), 'ms': np.zeros(0, np.float32), 'rle': []}
            else:
                m0 = mask_util.decode({'size': list(ctx.walk.inst(q).shape), 'counts': F['rle'][0].encode()}).astype(bool)
                key = (int(F['src'][0]), int(F['src'][-1]), hashlib.sha256(m0.tobytes()).hexdigest())
                if key not in runs:
                    runs[key] = track(ctx, int(F['src'][0]), m0, int(F['src'][-1]))
                    while len(runs) > 16:  # questions in frame order: the same start comes close together
                        runs.pop(next(iter(runs)))
                ready = float(F['ready'][0]) - float(F['ms'][0]) / 1000  # F's start mask was ready then
                st = stream(ctx.walk, ([int(k) for k in F['src']], [float(x) for x in F['ms']], runs[key][2]), q, ready)
            info = data['extra']['info'].get('F')
            with gzip.open(a.out / seq / f"{qu['qid']}.pkl.gz", 'wb') as fh:
                pickle.dump({'qid': qu['qid'], 'q': q, 'end': end, 'streams': {name: st},
                             'extra': {'grounding_s': {name: data['extra']['grounding_s'].get('F')}, 'info': {name: info}}}, fh)
        log(f'{seq}: {len(group)} questions')


if __name__ == '__main__':
    main()
