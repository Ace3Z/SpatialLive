"""Qwen-3D experiments on Quest 3 stereo RGB-D sequences (quest3-stereo-rgbd, the format of our headset recordings,
specified in the repository's tools/quest_dataset.md).

    python tools/quest_experiments.py --data <dataset root> --out outputs/quest_exp/<run> --plan <plan.json> \
        [--overlay EXTRA.yaml] [--tag reference]

Run from qwen3d_turbo/: the weights are read from ckpts/qwen3d_3b.pth (a link to the README's weights/qwen3d_3b.pth
will do).

One process loads the model once (with an optional config overlay, merged after
the evaluation config) and runs every variant of the plan. A variant builds a scene from one sequence:
  frames      number of left-camera views, spread uniformly over [window_start, window_end] of the walk
  long_edge   image size given to the model (Quest frames are 1280 x 1280)
  voxel       voxel size (m) of the fused scene point cloud (ScanNet++ fixtures use a 5 cm mesh)
  rot_deg, trans_m, seed   Gaussian error added to each view's pose (rotation axis-angle sigma, translation sigma)
  time_offset_ms           each view's pose taken at timestamp + offset (interpolated in the frame table)
Depth: the Meta depth image nearest in time, reprojected into the view with the view's (possibly perturbed) pose,
as a wrong RGB pose would misplace it. Queries: grounding phrases (top-scored mask, the evaluator's rule) and QA
questions (generated text). Each variant writes <out>/<tag>/<variant>/result.json and masks.npz.
"""

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

import subprocess


# ---------------------------------------------------------------- sequence access

def read_csv(path):
    return list(csv.DictReader(open(path)))


def pose_of(row):
    T = np.eye(4)
    T[:3] = [[float(row[f"T{i}{j}"]) for j in range(4)] for i in range(3)]
    return T


def rot_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def rot_log(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-9:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


class Sequence:
    def __init__(self, root: Path):
        self.root = root
        self.name = root.name
        self.cal = json.loads((root / "calibration.json").read_text())
        rows = read_csv(root / "rgb" / "left_frames.csv")
        self.rows = [r for r in rows if r["pose_valid"] == "1" and r["depth_index"] != ""]
        self.t = np.array([int(r["timestamp_ns"]) for r in self.rows], dtype=np.int64)
        self.T = np.stack([pose_of(r) for r in self.rows])
        self.depth = {r["depth_index"]: r for r in read_csv(root / "depth" / "frames.csv")}
        self.depth_t = np.array([int(r["timestamp_ns"]) for r in self.depth.values()], dtype=np.int64)
        self.depth_ids = list(self.depth.keys())
        self._frames = {}
        self._depth_pts = {}

    def pose_at(self, t_ns):
        """Camera pose at any time inside the sequence: linear position, geodesic rotation between frame poses."""
        i = int(np.clip(np.searchsorted(self.t, t_ns), 1, len(self.t) - 1))
        a = (t_ns - self.t[i - 1]) / max(1, self.t[i] - self.t[i - 1])
        a = float(np.clip(a, 0, 1)) if self.t[0] <= t_ns <= self.t[-1] else float(a)
        T0, T1 = self.T[i - 1], self.T[i]
        T = np.eye(4)
        T[:3, :3] = T0[:3, :3] @ rot_exp(a * rot_log(T0[:3, :3].T @ T1[:3, :3]))
        T[:3, 3] = T0[:3, 3] + a * (T1[:3, 3] - T0[:3, 3])
        return T

    def frames(self, indices, size):
        """Decoded left frames (video_frame indices) at size x size, cached."""
        need = [i for i in indices if (i, size) not in self._frames]
        if need:
            expr = "+".join(f"eq(n\\,{i})" for i in sorted(need))
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.root / "rgb" / "left.mp4"),
                                  "-vf", f"select='{expr}',scale={size}:{size}", "-fps_mode", "passthrough",
                                  "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
            arr = np.frombuffer(raw, np.uint8).reshape(-1, size, size, 3)
            assert len(arr) == len(need), (len(arr), len(need))
            for i, img in zip(sorted(need), arr):
                self._frames[(i, size)] = img
        return [self._frames[(i, size)] for i in indices]

    def K(self, size):
        K0 = np.array(self.cal["rgb"]["left"]["K"], dtype=np.float64)
        s = size / self.cal["rgb"]["left"]["width"]
        K = K0.copy()
        K[0, 0] *= s
        K[1, 1] *= s
        K[0, 2] = (K0[0, 2] + 0.5) * s - 0.5
        K[1, 2] = (K0[1, 2] + 0.5) * s - 0.5
        return K

    def depth_points(self, depth_index):
        if depth_index not in self._depth_pts:
            d = self.depth[depth_index]
            mm = np.asarray(Image.open(self.root / "depth" / f"{int(depth_index):06d}.png")).astype(np.float32)
            v, u = np.nonzero(mm)
            z = mm[v, u] / 1000
            fx, fy, cx, cy = (float(d[k]) for k in ("fx", "fy", "cx", "cy"))
            cam = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], 1)
            T = pose_of(d)
            self._depth_pts[depth_index] = (cam @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
        return self._depth_pts[depth_index]

    def nearest_depth(self, t_ns):
        return self.depth_ids[int(np.argmin(np.abs(self.depth_t - t_ns)))]


def render_depth(points, T, K, size, footprint):
    cam = (points - T[:3, 3]) @ T[:3, :3]
    cam = cam[cam[:, 2] > 0.1]
    u = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
    v = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
    zbuf = np.full((size, size), np.inf, np.float32)
    k = max(1, int(np.ceil(footprint)))
    u0 = np.round(u - (k - 1) / 2).astype(np.int64)
    v0 = np.round(v - (k - 1) / 2).astype(np.int64)
    for dy in range(k):
        for dx in range(k):
            x, y = u0 + dx, v0 + dy
            ok = (x >= 0) & (x < size) & (y >= 0) & (y < size)
            np.minimum.at(zbuf, (y[ok], x[ok]), cam[ok, 2].astype(np.float32))
    return np.where(np.isfinite(zbuf), zbuf, 0).astype(np.float32)


def voxelise(points, colours, voxel):
    keys = np.floor(points / voxel).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, inverse, points)
    csum = np.zeros((len(counts), 3))
    np.add.at(csum, inverse, colours)
    return (sums / counts[:, None]).astype(np.float32), (csum / counts[:, None]).astype(np.float32)


def build_views(seq: Sequence, v: dict):
    """Images, depths, poses, K and fused scene cloud for one variant."""
    n = v.get("frames", 32)
    size = v.get("long_edge", 448)
    lo, hi = v.get("window_start", 0.0), v.get("window_end", 1.0)
    a, b = int(round(lo * (len(seq.rows) - 1))), int(round(hi * (len(seq.rows) - 1)))
    pick = np.linspace(a, b, n).round().astype(int)
    rows = [seq.rows[i] for i in pick]
    images = seq.frames([int(r["video_frame"]) for r in rows], size)
    K = seq.K(size)
    rng = np.random.default_rng(v.get("seed", 0))
    offset = v.get("time_offset_ms", 0.0)
    out = {"images": [], "depths": [], "poses": [], "K": K, "rows": rows, "rgb": images}
    fused, fused_rgb = [], []
    for r, img, i in zip(rows, images, pick):
        T = seq.T[i].copy() if offset == 0 else seq.pose_at(int(r["timestamp_ns"]) + int(offset * 1e6))
        if v.get("rot_deg", 0) > 0:
            T[:3, :3] = T[:3, :3] @ rot_exp(rng.normal(0, np.radians(v["rot_deg"]), 3))
        if v.get("trans_m", 0) > 0:
            T[:3, 3] += rng.normal(0, v["trans_m"], 3)
        did = seq.nearest_depth(int(r["timestamp_ns"]))
        footprint = K[0, 0] / float(seq.depth[did]["fx"]) * 1.5
        depth = render_depth(seq.depth_points(did), T, K, size, footprint)
        out["images"].append(img)
        out["depths"].append(depth)
        out["poses"].append(T)
        vv, uu = np.nonzero(depth[::2, ::2])
        vv, uu = vv * 2, uu * 2
        z = depth[vv, uu]
        cam = np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], 1)
        fused.append(cam @ T[:3, :3].T + T[:3, 3])
        fused_rgb.append(img[vv, uu].astype(np.float32))
    out["coords"], out["colours"] = voxelise(np.concatenate(fused), np.concatenate(fused_rgb), v.get("voxel", 0.05))
    return out


# ---------------------------------------------------------------- model

def make_cfg(out: Path, overlay, long_edge):
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from detectron2.engine import default_argument_parser
    from qwen3d import add_maskformer2_config, add_maskformer2_video_config
    from train import setup

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    add_maskformer2_video_config(cfg)
    cfg.merge_from_file("qwen3d/configs/qwen_3d.yaml")
    cfg.GENERATION = True
    cfg.USE_WANDB = False
    cfg.MODEL.WEIGHTS = str(Path("ckpts/qwen3d_3b.pth").resolve())
    cfg.INPUT.MIN_SIZE_TEST = long_edge
    cfg.INPUT.MAX_SIZE_TEST = long_edge
    cfg.SOLVER.TEST_IMS_PER_BATCH = 1
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.DATALOADER.TEST_NUM_WORKERS = 0
    cfg.VISUALIZE = False
    cfg.EXPORT_BENCHMARK_DATA = False
    cfg.OUTPUT_DIR = str(out)
    if overlay:
        cfg.merge_from_file(overlay)
    path = out / "config.yaml"
    path.write_text(cfg.dump())
    return setup(default_argument_parser().parse_args([
        "--config-file", str(path), "--eval-only", "USE_WANDB", "False", "OUTPUT_DIR", str(out),
        "SOLVER.TEST_IMS_PER_BATCH", "1", "DATALOADER.NUM_WORKERS", "0"]))


def make_sample(cfg, processor, views, name):
    import torch
    from qwen3d.data_video.data_utils import get_multiview_xyz, qwen_preprocess_frames

    images = [torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))) for im in views["images"]]
    depths = [torch.from_numpy(d) for d in views["depths"]]
    poses = [torch.from_numpy(T).float() for T in views["poses"]]
    intr = [torch.from_numpy(views["K"].astype(np.float32)) for _ in images]
    h, w = images[0].shape[-2:]
    coords = views["coords"]
    multiscale, pc, xyz, gh, gw = get_multiview_xyz(
        shape=(len(images), h, w), size_divisibility=cfg.INPUT.SIZE_DIVISIBILITY, depths=depths, poses=poses,
        intrinsics=intr, is_train=False, augment_3d=False, interpolation_method=cfg.MODEL.INTERPOLATION_METHOD,
        mask_valid=cfg.MASK_VALID, mean_center=cfg.MEAN_CENTER, do_rot_scale=False,
        scannet_pc=torch.from_numpy(coords), scales=cfg.MULTIVIEW_XYZ_SCALES)
    pixels, grids = qwen_preprocess_frames(processor.image_processor, images)
    labels = np.full((len(coords), 2), -1, dtype=np.int64)
    labels[: min(50, len(coords))] = [1, 0]  # dummy object: no labels exist; nothing is evaluated inside the model
    return {
        "decoder_3d": True, "actual_decoder_3d": True, "full_scene_dataset": True,
        "images": images, "depths": depths, "poses": poses, "intrinsics": intr,
        "multi_scale_xyz": multiscale, "original_xyz": xyz, "new_h": gh, "new_w": gw,
        "scannet_coords": pc, "scannet_color": torch.from_numpy(views["colours"]),
        "scannet_labels": torch.from_numpy(labels), "scannet_segments": torch.arange(len(coords)),
        "qwen_pixel_values": pixels, "qwen_grid_thw": grids, "qwen_fcs": None,
        "num_classes": 1, "all_classes": {0: "object"}, "height": h, "width": w,
        "file_name": f"{name}/rgb/frame.png", "dataset_name": "quest_ref_scannetpp_single_test",
    }


def make_ref(cfg, processor, caption, qa=False):
    from qwen3d.data_video.sentence_utils import create_positive_map
    if qa:
        span = [0, len(caption)]
    else:
        start = caption.find(" ") + 1 if caption.lower().startswith(("the ", "a ", "an ")) else 0
        span = [start, len(caption)]
    tok = processor.tokenizer(caption, return_tensors="pt", max_length=cfg.MODEL.MAX_SEQ_LEN, truncation=True)
    return {"text_caption": caption, "target_id": 0, "anchor_ids": [], "anchors_names": [], "target_name": caption[span[0]:],
            "tokens_positive": [[span]], "positive_map": create_positive_map(tok, [[span]], cfg.MODEL.MAX_SEQ_LEN),
            "positive_map_od": None, "annotation_id": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--overlay", default="")
    parser.add_argument("--tag", default="reference")
    parser.add_argument("--only", default="", help="comma-separated variant names to run")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    out = (args.out / args.tag).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoProcessor
    from detectron2.checkpoint import DetectionCheckpointer
    from train import Trainer

    size0 = plan.get("long_edge", 448)
    cfg = make_cfg(out, args.overlay, size0)
    processor = AutoProcessor.from_pretrained(cfg.QWEN_MODEL, min_pixels=cfg.INPUT.MIN_PIXEL, max_pixels=cfg.INPUT.MAX_PIXEL)
    torch.cuda.set_device(0)
    t = time.perf_counter()
    model = Trainer.build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()
    if hasattr(model, "set_fast_decoder_attention"):
        model.set_fast_decoder_attention(cfg.INFERENCE.FAST_DECODER_ATTENTION)
    load_s = time.perf_counter() - t
    (out / "run.json").write_text(json.dumps({"overlay": args.overlay, "model_load_s": load_s, "gpu": torch.cuda.get_device_name(),
                                              "torch": torch.__version__, "cuda": torch.version.cuda}, indent=2))
    dtype = getattr(torch, cfg.SOLVER.AMP.DTYPE)
    seqs = {}
    only = set(filter(None, args.only.split(",")))
    for v in plan["variants"]:
        if only and v["name"] not in only:
            continue
        vdir = out / v["name"]
        if (vdir / "result.json").exists():
            print("skip (done)", v["name"], flush=True)
            continue
        vdir.mkdir(parents=True, exist_ok=True)
        if v["sequence"] not in seqs:
            seqs[v["sequence"]] = Sequence(args.data / v["sequence"])
        seq = seqs[v["sequence"]]
        result = {"variant": v, "tag": args.tag, "overlay": args.overlay, "queries": [], "qa": []}
        try:
            t = time.perf_counter()
            views = build_views(seq, v)
            sample = make_sample(cfg, processor, views, seq.name)
            result.update(build_s=time.perf_counter() - t, scene_points=len(views["coords"]),
                          video_frames=[int(r["video_frame"]) for r in views["rows"]],
                          depth_coverage=float(np.median([(d > 0).mean() for d in views["depths"]])))
            masks = {}
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
                torch.cuda.synchronize()
                t = time.perf_counter()
                batch = model.prepare_scene([sample])
                torch.cuda.synchronize()
                result["prepare_s"] = time.perf_counter() - t
                for caption in v.get("queries", []):
                    ref = make_ref(cfg, processor, caption)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    output = model([{**batch[0], "sr3d_data": [copy.deepcopy(ref)]}])
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - t) * 1000
                    if isinstance(output, tuple):
                        output = output[1]
                    inst = output[0]["instances_3d"]
                    scores = inst["pred_scores"][:, 0].float()
                    order = torch.argsort(scores, descending=True)
                    probs = torch.sigmoid(inst["pred_masks"][order[:3]].float()).cpu().numpy()[:, : len(views["coords"])]
                    masks[caption] = probs.astype(np.float16)
                    result["queries"].append({"query": caption, "wall_ms": ms,
                                              "top_scores": [float(scores[i]) for i in order[:3]],
                                              "mask_points": int((probs[0] > 0.5).sum())})
                for question in v.get("qa", []):
                    ref = make_ref(cfg, processor, question, qa=True)
                    s = {**batch[0], "sr3d_data": [ref], "dataset_name": "quest_scanqa_ref_scannetpp_single_test",
                         "do_generate": True, "generate_only": True}
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    output = model([s])
                    torch.cuda.synchronize()
                    text = output[0] if isinstance(output, tuple) else None
                    if isinstance(text, list):
                        text = text[0]
                    result["qa"].append({"question": question, "answer": text, "wall_ms": (time.perf_counter() - t) * 1000})
                    print(json.dumps(result["qa"][-1]), flush=True)
            result["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / 2**30
            result["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
            np.savez_compressed(vdir / "masks.npz", coords=views["coords"], colours=views["colours"].astype(np.uint8),
                                queries=np.array(list(masks)) if masks else np.array([]),
                                probs=np.stack(list(masks.values())) if masks else np.zeros((0,)),
                                poses=np.stack(views["poses"]), K=views["K"],
                                video_frames=np.array(result["video_frames"]))
            result["status"] = "ok"
            del batch, sample
        except torch.cuda.OutOfMemoryError as e:
            result.update(status="oom", error=str(e)[:500])
        except Exception as e:  # keep going with the other variants; the error is in the result
            import traceback
            result.update(status="error", error=traceback.format_exc()[-3000:])
        torch.cuda.empty_cache()
        (vdir / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({"variant": v["name"], "status": result["status"], "prepare_s": result.get("prepare_s"),
                          "query_ms": [round(q["wall_ms"]) for q in result["queries"]],
                          "peak_alloc_gib": result.get("peak_alloc_gib")}), flush=True)


if __name__ == "__main__":
    main()
