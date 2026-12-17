"""Live ask server: the headset streams posed RGB frames and depth snapshots while you walk; a question is answered by
Qwen-3D from the views streamed so far, and "show me the X" questions return the object's 3D points in Unity world
coordinates so the app can draw them world-locked.

Runs in the qwen3d environment (requirements.txt pins its web server too), from qwen3d_turbo/, one GPU visible, next to
the SAM 3 server (server/app.py) on port 8000:

    cd qwen3d_turbo
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
        LIVE_ASK_WEIGHTS=../weights/qwen3d_3b.pth python -m uvicorn live_ask:app --app-dir tools --host 127.0.0.1 --port 8001

The Quest app reaches it at 127.0.0.1:8001 (ssh -L 8001 to the GPU machine, then adb reverse tcp:8001 tcp:8001).

The scene each question sees is built as in quest_experiments.py: up to VIEWS views spread over the walk so far, the
newest always included, depth splatted into each view, 5 cm fused points. A background thread prepares the scene again
as new frames arrive, and a question reuses the prepared scene while it misses at most FRESH_S (5 s) of the newest
frames, so it usually skips the scene build.
Grounding is the SAM 3 and Qwen-3D combination of sam_guided_grounding.py: Qwen-3D's top 5 for the query over the fused
points; SAM 3 (POST /v1/detect of the server on port 8000) finds the target noun in every view Qwen-3D saw; the
detections are lifted onto the fused points and merged into 3D candidates, and sam_guided_grounding.ground chooses the
object. Differences from the offline pipeline: the "vertices" are the 5 cm fused points (there is no mesh), so there is
no snapping to mesh segments; the views are this walk's VIEWS spread over it.
LIVE_ASK_SAM=0 turns SAM 3 off: Qwen-3D's top-1 alone. The SAM 3 server is reached at LIVE_ASK_SAM_URL (default
http://127.0.0.1:8000/v1/detect); LIVE_ASK_TRACK_ACTIVE_URL (default its /v1/track/active) tells when live tracking runs.

A question naming several objects ("the plant and the keyboard", at most MAX_PARTS) grounds each as its own query on
the same prepared scene: the first is answered at once with `more_id` and `parts`, the others are fetched one by one
from GET /v1/live/more/{more_id}?index=k as they are found; the last carries the answer for all of them.

POST /v1/live/say reads an answer out with Piper (piper_worker.py, run by PIPER_PYTHON with the voice in PIPER_DIR);
without it the app falls back to the headset's own voice.
"""
import copy
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, Response, UploadFile
from PIL import Image

HERE = Path(__file__).resolve().parent
TURBO = Path(os.environ.get('QWEN3D_TURBO', Path.cwd()))
sys.path[:0] = [str(HERE), str(TURBO / 'tools'), str(TURBO)]
import quest_recording_to_scene as conv  # noqa: E402

SIZE = 448  # model views: square, as in quest_experiments.py (long_edge 448)
VIEWS = int(os.environ.get('LIVE_ASK_VIEWS', 32))
VOXEL = 0.05
MAX_POINTS = 4000
FRESH_S = float(os.environ.get('LIVE_ASK_FRESH_S', 5.0))  # an answer may miss at most this much of the newest walk; preparing takes ~3.5 s while frames keep coming
# On a slow shared GPU, a larger LIVE_ASK_FRESH_S lets a question reuse an older prepared scene instead of waiting.
BACKGROUND_EVERY_S = float(os.environ.get('LIVE_ASK_BACKGROUND_EVERY_S', 0.0))  # rest between background prepares (0: prepare as soon as new frames came)
# While live tracking runs (the segmentation server says so), a background prepare, many seconds of Qwen-3D on the shared
# GPU, starved tracking to a few frames a second, and the tracker slipped onto what is next to the object: then it
# prepares at most this often (questions reuse a scene up to FRESH_S old)
TRACKING_BACKGROUND_EVERY_S = float(os.environ.get('LIVE_ASK_TRACKING_BACKGROUND_EVERY_S', 45.0))
TRACK_ACTIVE_URL = os.environ.get('LIVE_ASK_TRACK_ACTIVE_URL', 'http://127.0.0.1:8000/v1/track/active')
SAM_VIEWS = int(os.environ.get('LIVE_ASK_SAM_VIEWS', VIEWS))  # SAM 3 looks at this many views, spread over the walk (each costs ~0.4 s); fewer answers faster
SAM_URL = os.environ.get('LIVE_ASK_SAM_URL', 'http://127.0.0.1:8000/v1/detect')
USE_SAM = os.environ.get('LIVE_ASK_SAM', '1') == '1'
B_THRESHOLD = 0.1  # SAM 3 score threshold of the combination (sam_guided_grounding.THRESHOLD)
# Spoken fillers before the question ("Um, where's the phone"), dropped before matching.
FILLER = re.compile(r"^(?:\s*(?:um+|uh+|erm|hmm+|so|okay|ok|hey|well|and|like)\b[\s,.]*)+", re.I)
GROUND = re.compile(r"^\s*(?:can you |could you |please |hey )?(?:show(?: me)?|where(?: is|'s| are|'re)|where did (?:i|we|you) "
                    r"(?:put|leave)|find(?: me)?|highlight|point (?:to|at)|locate|look for|i'?m looking for|i am looking for)"
                    r"\s+(.+?)(?:\s+to me)?[\s?.!]*$", re.I)
ARTICLE = re.compile(r'^(?:the|a|an|my|your|our|his|her|their|this|that)\s', re.I)


# "Show me the plant and the keyboard": up to MAX_PARTS objects asked at once, each grounded as its own question on
# the one prepared scene. The first comes back with the answer; the rest in a background thread, fetched one by one
# from /v1/live/more (each one marked as soon as it is found). Qwen-3D grounds one referred object per query, so this
# is several single groundings in a row, not one multi-object grounding.
MAX_PARTS = 3
PARTS = re.compile(r'\s*,\s*(?:and\s+)?|\s+and\s+', re.I)
MORE = {}  # more_id -> {'objects': [...], 'done': bool, 'answer': str}; the newest MORE_KEPT kept
MORE_KEPT = 20


def split_targets(phrase):
    """The objects a phrase asks for: ["the plant", "the keyboard"], or [phrase] when it is one ("the black and white
    mug": "black" names nothing; "the cup between the laptop and the lamp": a relation, not two objects)."""
    if re.search(r'\bbetween\b', phrase, re.I):
        return [phrase]
    parts = [p.strip() for p in PARTS.split(phrase.strip()) if p.strip()]
    if not 2 <= len(parts) <= MAX_PARTS or not all(names_a_thing(p.rstrip('?.! ')) for p in parts):
        return [phrase]
    return parts


def listed(names):
    """ "the plant", "the plant and the keyboard", "the plant, the mug and the keyboard" """
    names = [the(n) for n in names]
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]


def ground_phrase(phrase, scene):
    """One object of a "where is" question: (part, found), part with its target noun, points, center, size, raw and
    timings_ms; None when the phrase names no object."""
    target = re.sub(r'^(?:the|a|an|my|our)\s+', '', phrase.strip(), flags=re.I)
    target = re.sub(r'\s+(?:please|for me)$', '', target, flags=re.I)
    if not target or target.lower() in ('the', 'a', 'an', 'it', 'that', 'this', 'me'):
        return None
    # Qwen-3D grounds the whole phrase ("the box next to the monitor"); SAM 3 looks for its target noun ("box")
    query = re.sub(r'\s+(?:please|for me)$', '', phrase.strip(), flags=re.I)
    query = query if ARTICLE.match(query) else 'the ' + query
    # The name shown, said and searched for by SAM 3: "shoes", not "my shoes" (the parser keeps the possessive of the
    # query, which Qwen-3D still gets whole).
    noun = ARTICLE.sub('', target_of(query, target).strip() + ' ').strip() or target
    part = {'target': noun, 'raw': '', 'points': [], 'center': None, 'size': None, 'timings_ms': {}}
    return part, ground_into(part, scene, query, noun)


def ground_rest(more_id, phrases, scene, first_noun, first_found):
    """The other objects of a several-object question, one after the other on the same scene (holds the model)."""
    entry = MORE[more_id]
    found, missing = ([first_noun] if first_found else []), ([] if first_found else [first_noun])
    try:
        for phrase in phrases:
            with model.lock:
                result = ground_phrase(phrase, scene)
            if result is None:
                continue
            part, ok = result
            (found if ok else missing).append(part['target'])
            entry['objects'].append(part | {'found': ok})
            print(json.dumps({'more': more_id, 'target': part['target'], 'found': ok, 'n_points': len(part['points']),
                              'raw': part['raw']}), flush=True)
    except Exception as e:  # the app is waiting on it: end the list either way
        print('ground_rest failed:', repr(e), flush=True)
    answer = (f"Here's {listed(found)}." if found else '') + (f" I couldn't find {listed(missing)}." if missing else '')
    entry['answer'] = answer.strip()
    entry['done'] = True


def the(noun):
    """ "the kettle", but "my phone" as it is."""
    return noun if ARTICLE.match(noun + ' ') else 'the ' + noun


def names_a_thing(text):
    """Does the text only name a thing ("the kettle", "my red phone")? It needs a noun and no verb or question word
    (spaCy, the parser Qwen-3D's target noun comes from). "Who's the dumbest person around" does not."""
    try:
        from qwen3d.data_video.datasets import ref_coco_utils as parser
        parser.load_nlp_data()
        doc = parser.nlp(text)
    except Exception as e:
        print('spaCy unavailable:', repr(e), flush=True)
        return False
    return (any(t.pos_ in ('NOUN', 'PROPN') for t in doc)
            and not any(t.pos_ in ('VERB', 'AUX') or t.tag_ in ('WP', 'WP$', 'WRB', 'WDT') for t in doc))
NUM = dict(enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen'.split()))


def unity_of(zup):
    """z-up world (x, y = Unity z, z = Unity up) -> Unity world: the same axis swap."""
    return zup[:, [0, 2, 1]]


class Walk:
    """Frames and depth streamed so far. Frames keep a 448 x 448 RGB and their Unity camera; depth keeps DepthFrame."""

    def __init__(self):
        self.lock = threading.Lock()
        self.frames, self.depth = [], []
        self.version = 0

    def add_frame(self, meta, jpeg):
        cam = conv.RgbCamera.from_capture(meta['capture'])
        img = Image.open(io.BytesIO(jpeg)).convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        t = conv.camera_seconds(float(meta['capture'].get('sensor_timestamp_seconds', 0) or meta.get('grabbed_monotonic', 0)))
        frame = {'cam': cam.scaled(SIZE, SIZE), 'rgb': np.asarray(img), 't': t, 'depth': None}
        with self.lock:
            depth = list(self.depth[-8:])
        if depth:  # the snapshot nearest in time among the newest ones: the stream sends depth before its frame
            d = min(depth, key=lambda td: abs(td[0] - t))[1]
            frame['depth'] = np.nan_to_num(conv.depth_in_rgb_view(d, frame['cam']), nan=0.0).astype(np.float32)
        with self.lock:
            self.frames.append(frame)
            self.version += 1
            return len(self.frames)

    def add_depth(self, meta, raw):
        w, h = int(meta['width']), int(meta['height'])
        metres = np.frombuffer(raw, '<f4')
        if metres.size != w * h:
            raise ValueError(f'{metres.size} depth values for {w} x {h}')
        d = conv.DepthFrame(metres.reshape(h, w).copy(), meta['tan_left'], meta['tan_right'], meta['tan_up'], meta['tan_down'],
                            conv.quat_to_matrix(meta['rotation_world']), conv.vec(meta['position_world']))
        t, _ = conv.depth_time(meta)
        with self.lock:
            self.depth.append((t, d))
            return len(self.depth)

    def newest(self):
        with self.lock:
            return self.frames[-1]['t'] if self.frames else None

    def reset(self):
        with self.lock:
            self.frames, self.depth = [], []
            self.version += 1

    def views(self, n=VIEWS):
        """Up to n frames spread over the walk so far (newest included), each with its depth in the view (m, 0 = none)
        from the depth snapshot nearest in time, computed once per frame."""
        with self.lock:
            frames, depth = list(self.frames), list(self.depth)
        if not frames or not depth:
            return []
        pick = np.unique(np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int))
        times = np.array([t for t, _ in depth])
        out = []
        for i in pick:
            f = frames[i]
            if f['depth'] is None:
                d = depth[int(np.argmin(np.abs(times - f['t'])))][1]
                f['depth'] = np.nan_to_num(conv.depth_in_rgb_view(d, f['cam']), nan=0.0).astype(np.float32)
            out.append(f)
        return out


def fuse(views):
    pts, cols = [], []
    for f in views:
        cam, depth = f['cam'], f['depth']
        T = cam.pose_zup_opencv()
        v, u = np.nonzero(depth[::2, ::2])
        v, u = v * 2, u * 2
        z = depth[v, u]
        local = np.stack([(u - cam.cx) / cam.fx * z, (v - cam.cy) / cam.fy * z, z], 1)
        pts.append(local @ T[:3, :3].T + T[:3, 3])
        cols.append(f['rgb'][v, u].astype(np.float32))
    from quest_experiments import voxelise
    raw = np.concatenate(pts)
    coords, colours = voxelise(raw, np.concatenate(cols), VOXEL)
    # voxelise's order is np.unique's over the voxel keys: the same inverse maps each raw point to its fused point
    _, inverse = np.unique(np.floor(raw / VOXEL).astype(np.int64), axis=0, return_inverse=True)
    return coords, colours, raw.astype(np.float32), inverse.reshape(-1)


class Model:
    def __init__(self):
        import torch
        from detectron2.checkpoint import DetectionCheckpointer
        from transformers import AutoProcessor
        from quest_experiments import make_cfg
        from train import Trainer

        out = Path(os.environ.get('LIVE_ASK_OUT', '/tmp/live_ask'))
        out.mkdir(parents=True, exist_ok=True)
        self.torch = torch
        self.cfg = make_cfg(out, '', SIZE)
        self.processor = AutoProcessor.from_pretrained(self.cfg.QWEN_MODEL, min_pixels=self.cfg.INPUT.MIN_PIXEL,
                                                       max_pixels=self.cfg.INPUT.MAX_PIXEL)
        torch.cuda.set_device(0)
        self.model = Trainer.build_model(self.cfg)
        DetectionCheckpointer(self.model).load(os.environ.get('LIVE_ASK_WEIGHTS', self.cfg.MODEL.WEIGHTS))
        self.model.eval()
        if hasattr(self.model, 'set_fast_decoder_attention'):
            self.model.set_fast_decoder_attention(self.cfg.INFERENCE.FAST_DECODER_ATTENTION)
        self.dtype = getattr(torch, self.cfg.SOLVER.AMP.DTYPE)
        self.lock = threading.Lock()
        self.cache = None  # (walk version, views, coords, colours, batch, raw points, their fused point)
        self.cache_newest = -1e18

    def scene(self, walk, fresh_s=FRESH_S):
        """Prepared scene for the walk so far, reused while it misses at most fresh_s seconds of the newest frames
        (the background thread keeps it that fresh while you walk). Times in ms."""
        from quest_experiments import make_sample
        torch = self.torch
        version, newest = walk.version, walk.newest()
        if self.cache and (self.cache[0] == version or (newest is not None and self.cache_newest >= newest - fresh_s)):
            return self.cache[1:], {'build': 0.0, 'prepare': 0.0, 'scene_age_s': round(newest - self.cache_newest, 2)}
        t = time.perf_counter()
        views = walk.views()
        if len(views) < 2:
            return None, {}
        self.cache_newest = max(f['t'] for f in views)
        coords, colours, raw, inverse = fuse(views)
        sample = make_sample(self.cfg, self.processor, {
            'images': [f['rgb'] for f in views], 'depths': [f['depth'] for f in views],
            'poses': [f['cam'].pose_zup_opencv().astype(np.float32) for f in views],
            'K': views[0]['cam'].K()[:3, :3].astype(np.float32), 'coords': coords, 'colours': colours}, 'live')
        build = (time.perf_counter() - t) * 1000
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode(), torch.autocast('cuda', dtype=self.dtype):
            batch = self.model.prepare_scene([sample])
        torch.cuda.synchronize()
        self.cache = (version, views, coords, colours, batch, raw, inverse)
        self.prepared_at = time.perf_counter()
        return self.cache[1:], {'build': build, 'prepare': (time.perf_counter() - t) * 1000}

    def qa(self, batch, question):
        from quest_experiments import make_ref
        torch = self.torch
        ref = make_ref(self.cfg, self.processor, question, qa=True)
        s = {**batch[0], 'sr3d_data': [ref], 'dataset_name': 'quest_scanqa_ref_scannetpp_single_test',
             'do_generate': True, 'generate_only': True}
        with torch.inference_mode(), torch.autocast('cuda', dtype=self.dtype):
            output = self.model([s])
        text = output[0] if isinstance(output, tuple) else None
        return (text[0] if isinstance(text, list) else text or '').strip()

    def ground(self, batch, caption, n_points, k=5):
        """Top-k proposals (prob > 0.5 over the fused points, best first) and their scores."""
        from quest_experiments import make_ref
        torch = self.torch
        ref = make_ref(self.cfg, self.processor, caption)
        with torch.inference_mode(), torch.autocast('cuda', dtype=self.dtype):
            output = self.model([{**batch[0], 'sr3d_data': [copy.deepcopy(ref)]}])
        if isinstance(output, tuple):
            output = output[1]
        inst = output[0]['instances_3d']
        scores = inst['pred_scores'][:, 0].float()
        order = torch.argsort(scores, descending=True)[:k]
        probs = torch.sigmoid(inst['pred_masks'][order].float()).cpu().numpy()[:, :n_points]
        return probs > 0.5, scores[order].cpu().numpy()


def sam3_detections(views, noun):
    """Per view, SAM 3's detections of the noun as sam_guided_grounding takes them: (scores [N], masks bool [N, H, W]) at the view's
    size. None when the SAM 3 server cannot be reached."""
    import base64
    import urllib.request

    boundary = '----liveask'
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="prompt"\r\n\r\n{noun}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="score_thr"\r\n\r\n{B_THRESHOLD}\r\n').encode()
    for k, f in enumerate(views):
        buf = io.BytesIO()
        Image.fromarray(f['rgb']).save(buf, 'JPEG', quality=92)
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="images"; filename="v{k}.jpg"\r\n'
                 f'Content-Type: image/jpeg\r\n\r\n').encode() + buf.getvalue() + b'\r\n'
    body += f'--{boundary}--\r\n'.encode()
    req = urllib.request.Request(SAM_URL, body, {'Content-Type': f'multipart/form-data; boundary={boundary}'})
    try:
        res = json.loads(urllib.request.urlopen(req, timeout=60).read())
    except Exception as e:
        print('SAM 3 detect failed:', repr(e), flush=True)
        return None
    out = []
    for item in res['images']:
        h, w = item['height'], item['width']
        masks = [np.unpackbits(np.frombuffer(base64.b64decode(m), np.uint8), count=h * w).reshape(h, w).astype(bool)
                 for m in item['masks']]
        out.append((np.array(item['scores'], np.float32), np.stack(masks) if masks else np.zeros((0, h, w), bool)))
    return out


def combine(views, coords, proposals, proposal_scores, query, target):
    """The SAM 3 and Qwen-3D combination over the fused points: the chosen points (bool [V]), its branch and how many detections it had.
    proposals: Qwen-3D's top-k masks over the fused points (row 0 = Q), best first."""
    import torch
    import sam_guided_grounding as b

    detected = sam3_detections(views, target)
    if detected is None:
        return proposals[0], 'qwen top-1 (SAM 3 unreachable)', 0
    dev = 'cuda'
    pts = torch.as_tensor(coords, dtype=torch.float32, device=dev)
    geo = b.geometries(pts, [{'depth': torch.as_tensor(f['depth'], device=dev),
                              'intrinsic': torch.as_tensor(f['cam'].K()[:3, :3], dtype=torch.float32, device=dev),
                              'pose': torch.as_tensor(f['cam'].pose_zup_opencv(), dtype=torch.float32, device=dev)}
                             for f in views])
    found = []
    for k, ((scores, masks), g) in enumerate(zip(detected, geo)):
        if not len(scores):
            continue
        for inside, score in zip(b.lift(torch.as_tensor(masks, device=dev), g), scores.tolist()):
            if inside.any():
                found.append((k, score, inside))
    seen = torch.stack([g[2] for g in geo])
    print(f'combination "{target}": {sum(len(sc) for sc, _ in detected)} SAM 3 detections, {len(found)} on seen points; '
          f'points seen per view {seen.sum(1).float().mean():.0f} of {len(coords)}', flush=True)
    segments = torch.arange(len(coords), device=dev)  # no mesh: every point its own segment, so snapping changes nothing
    mask, branch = b.ground(found, seen, pts, torch.as_tensor(proposals, device=dev), proposal_scores, segments,
                            sentence=query, span=target)
    return mask.cpu().numpy(), branch, len(found)


def phrase(answer):
    a = answer.strip().rstrip('.')
    if a.lower() in ('yes', 'no'):
        return a.capitalize() + '.'
    if re.fullmatch(r'\d+', a):
        return "I don't see any." if int(a) == 0 else f'I count {NUM.get(int(a), a)}.'
    return (a[:1].upper() + a[1:] + '.') if a else "I'm not sure."


walk = Walk()
model = None
app = FastAPI(title='live ask')


def keep_prepared():
    """While you walk: prepare the scene again whenever new frames arrived and no question is being answered, so a
    question usually finds it ready (the first preparation after start is also the slow, cold one). After each, it rests
    BACKGROUND_EVERY_S (none by default), and while live tracking runs it prepares at most every TRACKING_BACKGROUND_EVERY_S."""
    last = -1e18
    while True:
        time.sleep(0.3)
        if model is None or not model.cache_newest < (walk.newest() or -1e18) - 0.5:
            continue
        if tracking_active() and time.monotonic() - last < TRACKING_BACKGROUND_EVERY_S:
            continue
        if model.lock.acquire(blocking=False):
            last = time.monotonic()
            try:
                model.scene(walk, fresh_s=0.0)
            except Exception as e:  # keep serving; the next question rebuilds and reports
                print('background prepare failed:', repr(e), flush=True)
            finally:
                model.lock.release()
            time.sleep(BACKGROUND_EVERY_S)


def tracking_active():
    """Is live tracking running on the segmentation server? False when it cannot be asked."""
    import urllib.request
    try:
        return bool(json.loads(urllib.request.urlopen(TRACK_ACTIVE_URL, timeout=0.5).read()).get('active'))
    except Exception:
        return False


def spread(items, n):
    """At most n of the items, evenly spread over them (first and last included)."""
    if len(items) <= n:
        return list(items)
    if n <= 1:
        return list(items[-1:])
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


@app.on_event('startup')
def load():
    global model
    model = Model()
    threading.Thread(target=keep_prepared, daemon=True).start()


@app.get('/v1/live/health')
def health():
    return {'ready': model is not None, 'frames': len(walk.frames), 'depth': len(walk.depth)}


@app.post('/v1/live/reset')
def reset():
    walk.reset()
    if model is not None:
        model.cache, model.cache_newest = None, -1e18
    return {'frames': 0, 'depth': 0}


@app.post('/v1/live/frame')
def frame(meta: str = Form(...), image: UploadFile = File(...)):
    return {'frames': walk.add_frame(json.loads(meta), image.file.read())}


@app.post('/v1/live/depth')
def depth(meta: str = Form(...), depth: UploadFile = File(...)):
    return {'depth': walk.add_depth(json.loads(meta), depth.file.read())}


WHO = re.compile(r"^\s*(?:who|whom|whose)\b", re.I)


def parse(text):
    """spaCy doc of text (the parser Qwen-3D's target noun comes from), or None."""
    try:
        from qwen3d.data_video.datasets import ref_coco_utils as parser
        parser.load_nlp_data()
        return parser.nlp(text)
    except Exception as e:
        print('spaCy unavailable:', repr(e), flush=True)
        return None


def resolve(text, about):
    """ "what's next to it?" with about "box" -> "what's next to the box?". Only pronoun it/this/that, not "this cup"."""
    if not about:
        return text
    doc = parse(text)
    if doc is None:
        return text
    words = []
    for t in doc:
        if t.lower_ in ('it', 'this', 'that') and t.pos_ == 'PRON':
            words.append(the(about) + t.whitespace_)
        else:
            words.append(t.text_with_ws)
    return ''.join(words)


def ground_into(out, scene, query, noun):
    """The combination on query (SAM 3 on noun); fills out's points, center, size, raw. False when nothing was found."""
    views, coords, colours, batch, raw, inverse = scene
    t = time.perf_counter()
    masks, scores = model.ground(batch, query, len(coords))
    out['timings_ms']['qwen'] = (time.perf_counter() - t) * 1000
    if USE_SAM:
        t = time.perf_counter()
        sam_views = spread(views, SAM_VIEWS)
        mask, how, n = combine(sam_views, coords, masks, scores, query, noun)
        out['timings_ms']['sam3_and_b'] = (time.perf_counter() - t) * 1000
        how = f'combination: {how}, {n} SAM 3 detections in {len(sam_views)} views'
    else:
        mask, how = masks[0], 'qwen top-1'
    out['raw'] = (out['raw'] + ' | ' if out['raw'] else '') + how
    if mask.sum() < 5:
        return False
    pts = unity_of(raw[mask[inverse]])  # every depth point in the chosen fused points' voxels
    if len(pts) > MAX_POINTS:
        pts = pts[np.random.default_rng(0).choice(len(pts), MAX_POINTS, replace=False)]
    lo, hi = pts.min(0), pts.max(0)
    out.update(points=np.round(pts, 4).tolist(), center=((lo + hi) / 2).round(4).tolist(), size=(hi - lo).round(4).tolist())
    return True


def target_of(query, fallback):
    try:
        from online_grounding import target_spans
        return ' '.join(query[b:e] for b, e in target_spans(query)) or fallback
    except Exception as e:  # the parser is missing: the words after the article
        print('target_spans failed:', repr(e), flush=True)
        return fallback


@app.post('/v1/live/ask')
def ask(question: str = Form(...), mode: str = Form(''), about: str = Form('')):
    """mode "ground": always ground (a "where is" question). mode "chat": where-questions and bare names are grounded,
    "who" questions are refused, anything else gets Qwen-3D's short answer. about: the object "it" means in chat (the
    followed or last found one); the rewritten question comes back in "asked".
    Other modes: grounding only for show/where/find questions, else Qwen-3D's answer."""
    t0 = time.perf_counter()
    out = {'question': question, 'asked': '', 'kind': 'qa', 'answer': '', 'raw': '', 'target': None, 'points': [],
           'center': None, 'size': None, 'views': 0, 'timings_ms': {}, 'error': ''}
    spoken = FILLER.sub('', question).strip()
    if mode == 'chat':
        resolved = resolve(spoken, about.strip())
        if resolved != spoken:
            out['asked'] = resolved
            spoken = resolved
        if WHO.match(spoken):
            out.update(error='Not about the room.', answer='I can only answer about the room around you.')
            return out
    m = GROUND.match(spoken)
    if mode in ('ground', 'chat') and not m and names_a_thing(spoken.rstrip('?.! ')):
        m = re.match(r'^\s*(.+?)[\s?.!]*$', spoken)  # a bare name is a "where is"
    if mode == 'ground' and not m:
        out.update(kind='ground', error='Not a question about where something is.',
                   answer="Ask where something is, like \u201cwhere's the kettle?\u201d")
        return out
    with model.lock:
        scene, times = model.scene(walk)
        if scene is None:
            out['error'] = 'Look around a little first: I have not seen enough yet.'
            out['answer'] = out['error']
            return out
        out['views'] = len(scene[0])
        out['timings_ms'].update(times)
        if not m:
            t = time.perf_counter()
            raw_answer = model.qa(scene[3], spoken.rstrip('?.! ') + '?')
            out.update(raw=raw_answer, answer=phrase(raw_answer))
            out['timings_ms']['answer'] = (time.perf_counter() - t) * 1000
        else:
            phrases = split_targets(m.group(1))
            result = ground_phrase(phrases[0], scene)
            if result is None:
                out.update(kind='ground', error='No object heard.', answer="Sorry, which object?")
                return out
            part, found = result
            timings = part.pop('timings_ms')
            out.update(part, kind='ground')
            out['timings_ms'].update(timings)
            noun = part['target']
            out['answer'] = f"Here's {the(noun)}." if found else f"I couldn't find {the(noun)}."
            if len(phrases) > 1:
                # The others after this answer, on the same scene; the app fetches them from /v1/live/more.
                more_id = uuid.uuid4().hex[:12]
                for old in list(MORE)[:-MORE_KEPT]:
                    MORE.pop(old, None)
                MORE[more_id] = {'objects': [], 'done': False, 'answer': ''}
                out.update(more_id=more_id, parts=len(phrases))
                threading.Thread(target=ground_rest, args=(more_id, phrases[1:], scene, noun, found), daemon=True).start()
    out['timings_ms']['total'] = (time.perf_counter() - t0) * 1000
    print(json.dumps({k: v for k, v in out.items() if k != 'points'} | {'n_points': len(out['points'])}), flush=True)
    return out


@app.get('/v1/live/more/{more_id}')
def more(more_id: str, index: int = 0):
    """Object `index` (0 = the second one asked for) of a several-object question: {"ready": false} until it is
    grounded; then its target, found, points, center, size, raw, and "last" with the whole spoken "answer" when it is
    the last one. {"ready": true, "last": true, "found": false} past the end."""
    entry = MORE.get(more_id)
    if entry is None:
        return {'ready': True, 'last': True, 'found': False, 'error': 'unknown more_id', 'answer': ''}
    if index < len(entry['objects']):
        last = entry['done'] and index == len(entry['objects']) - 1
        return entry['objects'][index] | {'ready': True, 'last': last, 'answer': entry['answer'] if last else ''}
    if entry['done']:
        return {'ready': True, 'last': True, 'found': False, 'points': [], 'answer': entry['answer']}
    return {'ready': False}


# Answers read out on the headset: the Quest's system text to speech can be switched off, so the server speaks.
# Piper (CPU, its own environment with piper-tts, tested with 1.9.0) runs as one persistent worker.
PIPER_DIR = Path(os.environ.get('PIPER_DIR', str(Path.home() / 'tools/piper')))  # holds en_US-lessac-medium.onnx
PIPER_PYTHON = os.environ.get('PIPER_PYTHON', str(PIPER_DIR / '.venv/bin/python'))
_voice = {'proc': None, 'lock': threading.Lock()}


def _piper():
    p = _voice['proc']
    if p is None or p.poll() is not None:
        p = subprocess.Popen([PIPER_PYTHON, str(HERE / 'piper_worker.py'), str(PIPER_DIR / 'en_US-lessac-medium.onnx')], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                             env={**os.environ, 'OMP_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': ''})
        if p.stdout.readline().strip() != 'ready':
            raise RuntimeError('piper worker did not start')
        _voice['proc'] = p
    return p


@app.post('/v1/live/say')
def say(text: str = Form(...)):
    """text -> 16-bit mono WAV of it spoken (Piper en_US lessac)."""
    text = ' '.join(text.split())[:400]
    if not text:
        return Response(status_code=400)
    with _voice['lock'], tempfile.NamedTemporaryFile(suffix='.wav') as f:
        try:
            p = _piper()
            p.stdin.write(json.dumps({'text': text, 'out': f.name}) + '\n')
            p.stdin.flush()
            status = p.stdout.readline().strip()
        except Exception as e:
            _voice['proc'] = None
            status = 'error ' + repr(e)
        if status != 'ok':
            print('say failed:', status, flush=True)
            return Response(status_code=500, content=status)
        return Response(content=Path(f.name).read_bytes(), media_type='audio/wav')
