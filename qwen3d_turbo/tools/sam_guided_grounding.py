"""Ground a query over mesh vertices with SAM 3 and Qwen-3D: SAM 3 draws the object; where the two disagree on
a referring sentence, Qwen-3D says which object.

Training-free. SAM 3 (text prompt = the target noun) runs on every view; each detection is lifted to the mesh
vertices it covers (vertex projection with a 5 cm depth test).
Detections of different views are merged greedily, best score first, into 3D candidates: a detection joins
the candidate whose part seen by its view it overlaps most (vertex IoU >= MERGE), never two detections of one
view. A vertex is in a candidate if at least TAU of the candidate's views that see it put it inside.
D, SAM 3's choice: the candidate with the largest summed SAM 3 score x (LAM + Qwen-3D support), support = max over
Qwen-3D's top-5 proposals of proposal score x vertex IoU with the candidate, drawn after the stray removal and the fill (below).
Q: Qwen-3D's top-1 proposal. The object (the combination):
  D and Q agree (vertex IoU > T_AGREE): D;
  they disagree and the query is a bare name (bare(): its words, without articles, 'this' and 'that', all among the
  target words): D;
  they disagree on a sentence: Qwen-3D's object, drawn as the SAM 3 candidate with the largest vertex IoU with Q (> 0),
  with the stray removal and the fill; no candidate overlaps Q: Q;
  Q empty: D; no SAM 3 candidate: Q.
Every SAM 3 outline (never Q) is then snapped to mesh over-segments: a segment with >= SNAP_PERCENT of its vertices
inside joins whole, the rest leave; if that empties the mask or keeps < SNAP_KEEP of it, the unsnapped mask stays.
The agreement test reads the unsnapped D. Segments: --segments (ScanNet's
segs.json) or segment_mesh on the bundle's faces.
Stray removal: a SAM 3 mask loses its small detached pieces (stray lifted vertices that stretch its box): pieces are
the connected components of its vertices linked within CLEAN_RADIUS; a piece stays if it has at least CLEAN_SHARE
of the largest piece's vertices. Then vertices no view sees join it if their nearest seen vertex within FILL is in it.
Merging settings picked on the dev split of the Replica benchmark; choice and cleanup
settings on the Replica dev split and a ScanRefer dev set of 50 ScanNet training scenes. The
combination itself was picked post hoc.

Runs in an env with the sam3 package and transformers >= 5, one GPU:
    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -I tools/sam_guided_grounding.py --bundle inputs.pt \
        --text "the vase" --output mask.npy --qwen-masks top5_masks.npy --qwen-scores top5_scores.npy \
        [--target "$(cat target.txt)"] [--sentence S] [--segments segs.json] [--frames f0.jpg ... --depths d0.png ...]
"""
import argparse
import json
import os
import string
import time
from pathlib import Path

import numpy as np
import torch

DEPTH_TOL = 0.05  # m; a vertex is seen if its depth is within 5 cm of the sensor depth
THRESHOLD = 0.1  # SAM 3 detection score (sigmoid x presence) kept; weak detections still add views to a candidate
MERGE = 0.25     # vertex IoU of a detection with the part of a candidate its view sees, to join that candidate
TAU = 0.3        # share of a candidate's seeing views that must put a vertex inside
FILL = 0.05      # m; unseen vertices (bottoms, backs) join the mask from their nearest seen vertex this close
LAM = 1.0        # Qwen-3D support (0..1) can at most double a candidate's SAM 3 score
T_AGREE = 0.25   # D and Q are one object above this vertex IoU
ARTICLES = {'the', 'a', 'an', 'this', 'that'}  # left out of the sentence by the bare-name test
SNAP_PERCENT, SNAP_KEEP = 30, 0.5  # snapping: segments >= 30% inside join whole; keep >= 50% else unsnapped
SEG_K, SEG_MIN_VERTICES = 0.01, 20  # segment_mesh: ScanNet Segmentator's kThresh and segMinVerts (.010000 segs)
CLEAN_RADIUS = 0.05  # m; vertices of a mask this close are one piece (chosen on dev)
CLEAN_SHARE = 0.02   # a piece stays if it has at least this share of the largest piece's vertices


class Sam3Text:
    """SAM 3 text-prompted detection under bf16 autocast, as this repository's server/segment.py runs it."""

    def __init__(self, threshold=THRESHOLD):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        with torch.autocast('cuda', dtype=torch.bfloat16):
            # SAM3_CHECKPOINT: a local sam3.pt, as server/segment.py reads it; unset: facebook/sam3 from the Hugging Face cache
            self.processor = Sam3Processor(build_sam3_image_model(checkpoint_path=os.environ.get('SAM3_CHECKPOINT')))
        # the processor compares in bfloat16 (0.3 is 0.3008 there): ask it for a little less, filter exactly here
        self.processor.confidence_threshold = 0.99 * (threshold - 0.00005)
        self.threshold = threshold

    def embed(self, image):
        from PIL import Image
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.processor.set_image(Image.fromarray(image))

    def detect(self, state, noun):
        """Masks (bool [N, H, W], GPU) and scores (float [N]) of the noun in an embedded image."""
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = self.processor.set_text_prompt(state=state, prompt=noun)
        scores = out['scores'].float()
        keep = scores > self.threshold
        return out['masks'][:, 0][keep], scores[keep]


def project(coords, depth, intrinsic, pose):
    """Pixel (row, col) of every vertex and whether the view sees it (in frame, depth agrees)."""
    # float64: SAM 3's loader turns TF32 matmul on for the process, which moves about 1 in 8 vertices by a pixel
    cam = (coords.double() - pose[:3, 3].double()) @ pose[:3, :3].double()  # pose is camera to mesh
    z = cam[:, 2]
    uv = cam[:, :2] / z.clamp(min=1e-6)[:, None] * intrinsic.diagonal()[:2] + intrinsic[:2, 2]
    col, row = uv.round().long().unbind(1)
    h, w = depth.shape
    seen = (z > 0) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
    row, col = row.clamp(0, h - 1), col.clamp(0, w - 1)
    sensor = depth[row, col]
    return row, col, seen & (sensor > 0) & ((sensor - z).abs() < DEPTH_TOL)


def lift(masks, geometry):
    """Vertices (bool [N, V]) each 2D mask covers among those the view sees; masks are resized to the depth."""
    row, col, seen, size = geometry
    if len(masks) and tuple(masks.shape[-2:]) != size:
        masks = torch.nn.functional.interpolate(masks[:, None].float(), size, mode='nearest')[:, 0] > 0
    return masks[:, row, col] & seen


def detections(sam, states, geometries, noun):
    """(view, score, vertices bool [V]) of every detection of the noun that lands on a seen vertex."""
    found = []
    for f, (state, geometry) in enumerate(zip(states, geometries)):
        masks, scores = sam.detect(state, noun)
        for inside, score in zip(lift(masks, geometry), scores.tolist()):
            if inside.any():
                found.append((f, score, inside))
    return found


def merge(found, seen, merge_iou=MERGE, tau=TAU):
    """3D candidates of lifted detections: dicts with mask (bool [V]), scores and views, by summed score.
    Batched IoUs, with union storage growing with actual candidates rather than detections. Final vote and seen-by
    counts accumulate into per-vertex vectors instead of stacking all member views. Same candidates as the
    one-pair-at-a-time loop (kept in the tests): same order, ties to the last best."""
    if not found:
        return []
    unions = None
    clusters = []
    for j, (f, score, inside) in sorted(enumerate(found), key=lambda d: -d[1][1]):
        best, best_iou = None, merge_iou
        if clusters:
            inter, union = [], []
            for c0 in range(0, len(clusters), 512):  # limit comparison temporaries to 512 candidate rows
                part = unions[c0:min(c0 + 512, len(clusters))] & seen[f]
                inter += (part & inside).sum(1).tolist()
                union += (part | inside).sum(1).tolist()
                del part
            for i, c in enumerate(clusters):
                if f in c['views']:
                    continue  # two detections in one view are two instances
                overlap = inter[i] / max(union[i], 1)
                if overlap >= best_iou:
                    best, best_iou = i, overlap
        if best is None:
            best = len(clusters)
            if unions is None or best == len(unions):
                capacity = min(len(found), max(1, 2 * best))
                expanded = torch.empty((capacity, len(inside)), dtype=torch.bool, device=inside.device)
                if unions is not None:
                    expanded[:best].copy_(unions[:best])
                unions = expanded
                del expanded
            unions[best].copy_(inside)
            clusters.append({'views': [], 'scores': [], 'members': []})
        else:
            unions[best] |= inside
        c = clusters[best]
        c['views'].append(f)
        c['scores'].append(score)
        c['members'].append(j)
    del unions
    out = []
    for c in clusters:
        votes = torch.zeros_like(found[c['members'][0]][2], dtype=torch.float32)
        seen_by = torch.zeros_like(votes)
        for j, f in zip(c['members'], c['views']):
            votes.add_(found[j][2])
            seen_by.add_(seen[f])
        out.append({'mask': (votes > 0) & (votes >= tau * seen_by), 'scores': c['scores'], 'views': c['views']})
    return sorted(out, key=lambda c: -sum(c['scores']))


def geometries(coords, views):
    """Per view: (row, col, seen, depth size) of every vertex, at the depth's resolution."""
    return [(*project(coords, v['depth'], v['intrinsic'], v['pose']), tuple(v['depth'].shape)) for v in views]


def fill_unseen(mask, coords, seen_any, radius=FILL):
    """Vertices no view sees join the mask if their nearest seen vertex within radius is in it."""
    if radius <= 0 or not mask.any():
        return mask
    lo, hi = coords[mask].min(0).values - radius, coords[mask].max(0).values + radius
    box = ((coords >= lo) & (coords <= hi)).all(1)
    hidden, seen_idx = (box & ~seen_any).nonzero()[:, 0], (box & seen_any).nonzero()[:, 0]
    out = mask.clone()
    # SAM 3's loader turns TF32 matmul on for the process; cdist's matmul would then miss 5 cm by centimetres
    tf32, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, False
    try:
        for chunk in hidden.split(2048):
            dist, nearest = torch.cdist(coords[chunk], coords[seen_idx]).min(1)
            out[chunk] = (dist <= radius) & mask[seen_idx[nearest]]
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return out


def components(points, radius, chunk=2048):
    """Piece of every point (the input index of a point of its piece); points at most radius apart are linked."""
    axis = int((points.max(0).values - points.min(0).values).argmax())  # sweep along the longest side: thin slabs
    order = points[:, axis].argsort()
    p = points[order].double()  # cdist without TF32 (SAM 3's loader turns it on), as in fill_unseen
    x = p[:, axis].contiguous()
    src, dst = [], []
    for s in range(0, len(p), chunk):  # pairs (i, j >= s): j lies within radius along the axis
        e = min(s + chunk, len(p))
        hi = int(torch.searchsorted(x, x[e - 1:e] + radius, right=True))
        i, j = (torch.cdist(p[s:e], p[s:hi]) <= radius).nonzero(as_tuple=True)
        src.append(i + s)
        dst.append(j + s)
    src, dst = torch.cat(src), torch.cat(dst)
    label = torch.arange(len(p), device=p.device)
    while True:  # smallest label over the links, then pointer jumping, until nothing changes
        new = label.scatter_reduce(0, src, label[dst], 'amin').scatter_reduce(0, dst, label[src], 'amin')
        new = new[new]
        if torch.equal(new, label):
            break
        label = new
    out = torch.empty_like(label)
    out[order] = order[label]
    return out


def remove_strays(mask, coords, radius=CLEAN_RADIUS, share=CLEAN_SHARE):
    """The mask without its small detached pieces; the largest piece always stays, so does any piece with at least
    share of its vertices (an object in several real pieces)."""
    if radius <= 0 or not mask.any():
        return mask
    idx = mask.nonzero()[:, 0]
    piece = components(coords[idx], radius)
    size = torch.bincount(piece, minlength=len(idx))
    out = torch.zeros_like(mask)
    out[idx[size[piece] >= share * size.max()]] = True
    return out


def choose(candidates, proposals, proposal_scores, lam=LAM):
    """Index of the chosen candidate (D): summed SAM 3 score x (lam + best proposal score x IoU); None if none."""
    if not candidates:
        return None
    def support(c):
        inter = (proposals & c['mask']).sum(1).float()
        union = (proposals | c['mask']).sum(1).float().clamp(min=1)
        return float((torch.as_tensor(proposal_scores, device=inter.device).float() * inter / union).max())
    rank = [(support(c) + lam) * sum(c['scores']) for c in candidates]
    return max(range(len(candidates)), key=lambda i: rank[i])


def bare(sentence, span):
    """Is the sentence a bare name: its words, without punctuation, articles, 'this' and 'that', all among the target
    span's words?"""
    words = lambda s: set(s.lower().translate(str.maketrans('', '', string.punctuation)).split())  # noqa: E731
    return words(sentence) - ARTICLES <= words(span)


def vertex_iou(a, b):
    union = (a | b).sum().item()
    return (a & b).sum().item() / union if union else 0.


def overlapping_most(candidates, obj):
    """Index of the candidate with the largest vertex IoU with obj (first on ties); None if none overlaps it."""
    ious = [vertex_iou(c['mask'], obj) for c in candidates]
    best = max(range(len(ious)), key=lambda i: ious[i]) if ious else None
    return best if best is not None and ious[best] > 0 else None


def snap_to_segments(mask, segments):
    """Snapping: every mesh over-segment with at least SNAP_PERCENT of its vertices in
    the mask joins whole, the others leave; the mask stays as it is if that empties it or keeps less than SNAP_KEEP of it."""
    size = torch.bincount(segments)
    hit = torch.bincount(segments[mask], minlength=len(size))
    snapped = (hit * 100 >= SNAP_PERCENT * size)[segments]
    if not snapped.any() or int((snapped & mask).sum()) < SNAP_KEEP * int(mask.sum()):
        return mask
    return snapped


def segment_mesh(points, faces, c=SEG_K, min_verts=SEG_MIN_VERTICES):
    """Mesh over-segmentation for meshes without ScanNet's segs.json, a port of
    ScanNet's Segmentator: per-vertex normals (running float32 average of unit face normals); edge weight 1 - n_a.n_b,
    squared if n_b . unit(p_b - p_a) > 0; Felzenszwalb joining by ascending weight (threshold w + c / size), then small
    components (< min_verts) joined along the edges. Segment id (a vertex index) per vertex. CPU, pure Python: seconds
    for a ScanNet mesh, 10-30 s for a Replica one."""
    p = points.astype(np.float32)
    with np.errstate(invalid='ignore', divide='ignore'):
        fn = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        fn = (fn / np.linalg.norm(fn, axis=1, keepdims=True)).astype(np.float32)
        n, cnt, one = np.zeros((len(p), 3), np.float32), np.zeros(len(p), np.float32), np.float32(1)
        for f, nf in zip(faces.tolist(), fn):
            for i in f:
                t = one / (cnt[i] + one)
                n[i] = n[i] + (nf - n[i]) * t
                cnt[i] += one
        a = faces[:, [0, 0, 2]].reshape(-1)
        b = faces[:, [1, 2, 1]].reshape(-1)
        d = p[b] - p[a]
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        w = 1 - (n[a] * n[b]).sum(1)
        w = np.where((n[b] * d).sum(1) > 0, w * w, w).astype(np.float32)
    order = np.argsort(w, kind='stable')  # NaN weights last (never joined by the threshold rule, as in C++)
    a, b, w = a[order].tolist(), b[order].tolist(), w[order].tolist()
    c32 = np.float32(c)  # thresholds in float32, as the C++ floats
    parent, rank, size, thr = list(range(len(p))), [0] * len(p), [1] * len(p), [float(c32)] * len(p)

    def find(x):
        y = x
        while parent[y] != y:
            y = parent[y]
        parent[x] = y
        return y

    def join(x, y):
        if rank[x] > rank[y]:
            parent[y] = x
            size[x] += size[y]
        else:
            parent[x] = y
            size[y] += size[x]
            if rank[x] == rank[y]:
                rank[y] += 1

    for ea, eb, ew in zip(a, b, w):
        x, y = find(ea), find(eb)
        if x != y and ew <= thr[x] and ew <= thr[y]:
            join(x, y)
            x = find(x)
            thr[x] = float(np.float32(ew) + c32 / np.float32(size[x]))
    for ea, eb in zip(a, b):
        x, y = find(ea), find(eb)
        if x != y and (size[x] < min_verts or size[y] < min_verts):
            join(x, y)
    return np.array([find(i) for i in range(len(p))], np.int64)


def segments_of(path=None, points=None, faces=None):
    """Over-segment per vertex as 0..S-1 (GPU): ScanNet's <scene>_vh_clean_2.0.010000.segs.json, a .npy of ids per
    vertex, or, without a path, segment_mesh(points, faces)."""
    if path is None:
        ids = segment_mesh(points, faces)
    elif str(path).endswith('.json'):
        ids = np.array(json.loads(Path(path).read_text())['segIndices'])
    else:
        ids = np.load(path)
    return torch.from_numpy(np.unique(ids, return_inverse=True)[1].reshape(-1)).cuda()


def ground(found, seen, coords, proposals, proposal_scores, segments, sentence='', span=''):
    """Chosen mask (bool [V]) and its branch: 'agree', 'disagree_sam', 'disagree_qwen', 'no_qwen' (Q empty) or
    'no_sam3_candidate'. proposals: Qwen-3D's top-K masks, row 0 = Q. segments: mesh over-segment per vertex
    (segments_of) that SAM 3's outlines snap to; Q and the agreement test stay unsnapped. span: the target words the
    bare-name test compares the sentence with."""
    candidates = [c for c in merge(found, seen) if c['mask'].any()]
    draw = lambda m: fill_unseen(remove_strays(m, coords), coords, seen.any(0))  # noqa: E731
    snap = lambda m: snap_to_segments(m, segments)  # noqa: E731
    pick = choose(candidates, proposals, proposal_scores)
    top1 = proposals[0]
    sam = draw(candidates[pick]['mask']) if pick is not None else top1.clone()
    if not top1.any():
        return (snap(sam) if pick is not None else sam), 'no_qwen'
    if pick is None:
        return top1.clone(), 'no_sam3_candidate'
    if vertex_iou(sam, top1) > T_AGREE:
        return snap(sam), 'agree'
    if bare(sentence, span):
        return snap(sam), 'disagree_sam'
    best = overlapping_most(candidates, top1)  # Qwen-3D's object, drawn as the SAM 3 candidate overlapping it most
    return (snap(draw(candidates[best]['mask'])) if best is not None else top1.clone()), 'disagree_qwen'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--text', required=True, help='"the <noun>" or the noun: SAM 3\'s prompt')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--frames', nargs='*', type=Path, help='full-resolution RGB of the bundle views (same field of view)')
    parser.add_argument('--depths', nargs='*', type=Path, help='uint16 depth PNGs at the frames\' size')
    parser.add_argument('--depth-scale', type=float, default=6553.5, help='depth PNG units per metre (Replica)')
    parser.add_argument('--qwen-masks', required=True, type=Path, help='[K, V] bool, Qwen-3D top-K proposal masks, row 0 = top-1')
    parser.add_argument('--qwen-scores', required=True, type=Path, help='[K] their scores')
    parser.add_argument('--sentence', help='the query the bare-name test reads (default: --text); for a referring sentence, '
                        '--text is its target noun')
    parser.add_argument('--target', help='the target words the bare-name test compares the query with (default: --text); '
                        'ground_once.py writes Qwen-3D\'s to target.txt, the app sends its noun')
    parser.add_argument('--segments', type=Path, help='ScanNet\'s <scene>_vh_clean_2.0.010000.segs.json or a .npy of segment ids '
                        'per vertex, to snap to (default: segment the bundle\'s mesh faces)')
    args = parser.parse_args()

    from PIL import Image
    sample = torch.load(args.bundle, map_location='cpu', weights_only=False)[0][0]
    coords = sample['scannet_coords'].float().cuda()
    views = []
    for k, (image, depth, K, P) in enumerate(zip(sample['images'], sample['depths'], sample['intrinsics'], sample['poses'])):
        image = np.asarray(Image.open(args.frames[k]).convert('RGB')) if args.frames else image.permute(1, 2, 0).numpy()
        if args.depths:
            depth = torch.from_numpy(np.asarray(Image.open(args.depths[k])) / args.depth_scale)
        h, w = sample['depths'][k].shape
        for name, (a, b) in (('frame', image.shape[:2]), ('depth', depth.shape)):
            if abs(b / a * h / w - 1) > 0.01:  # else K, scaled per axis, projects into another field of view
                parser.error(f'view {k}: {name} {b} x {a} does not have the aspect ratio of the bundle view ({w} x {h})')
        K = K.float().clone()
        K[0] *= depth.shape[1] / sample['depths'][k].shape[1]  # the bundle K belongs to the bundle depth's size
        K[1] *= depth.shape[0] / sample['depths'][k].shape[0]
        views.append({'image': image, 'depth': depth.float().cuda(), 'intrinsic': K.cuda(), 'pose': P.float().cuda()})
    proposals = torch.from_numpy(np.load(args.qwen_masks)).bool().cuda()
    scores = np.load(args.qwen_scores)
    assert proposals.shape[1] == len(coords), 'proposals are not over the bundle mesh vertices'
    if args.segments is None and 'faces' not in sample:
        parser.error('needs --segments or a bundle with mesh faces (tools/ground_once.py writes them)')
    faces = None if args.segments else sample['faces'].numpy().astype(np.int64)
    if faces is not None and faces.shape[1] == 4:  # quads (the Replica meshes): two triangles each, as lift_fixes
        faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])
    segments = segments_of(args.segments, sample['scannet_coords'].numpy(), faces)
    assert len(segments) == len(coords), 'segments are not over the bundle mesh vertices'
    tick = time.perf_counter()
    sam, geo = Sam3Text(), geometries(coords, views)
    found = detections(sam, [sam.embed(v['image']) for v in views], geo, args.text.removeprefix('the '))
    mask, source = ground(found, torch.stack([g[2] for g in geo]), coords, proposals, scores, segments,
                          sentence=args.sentence or args.text, span=args.target or args.text)
    np.save(args.output, mask.cpu().numpy())
    print(f'{len(found)} detections -> {int(mask.sum())} vertices ({source}); {time.perf_counter() - tick:.2f}s with model load')


if __name__ == '__main__':
    main()
