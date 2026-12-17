"""Single-GPU timing with explicit scene reuse and inference tradeoff controls.

Run from qwen3d_turbo/ with PYTHONPATH=.: python tools/profile_inference.py --help
Use a real resolved evaluation config, matching checkpoint, and local dataset paths.
"""

import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import resource
import shutil
import subprocess
import time


def containers_copy(value):
    """Isolate mutable annotation containers without cloning scene tensors."""
    if isinstance(value, dict):
        return {k: containers_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [containers_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(containers_copy(v) for v in value)
    return value


def tensor_inventory(value, prefix="", result=None):
    import torch
    result = [] if result is None else result
    if isinstance(value, torch.Tensor):
        result.append({"path": prefix, "shape": list(value.shape), "dtype": str(value.dtype),
                       "device": str(value.device), "logical_bytes": value.numel() * value.element_size()})
    elif isinstance(value, dict):
        for key, item in value.items():
            tensor_inventory(item, f"{prefix}.{key}", result)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            tensor_inventory(item, f"{prefix}[{index}]", result)
    return result


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def outputs_to_cpu(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: outputs_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [outputs_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(outputs_to_cpu(v) for v in value)
    if hasattr(value, "to"):
        return value.to("cpu")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--scenes", type=int, default=3)
    parser.add_argument("--scene-start", type=int, default=0, help="Offset within a frozen input bundle")
    parser.add_argument("--queries", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-trace", action="store_true")
    parser.add_argument("--memory-history", action="store_true")
    parser.add_argument("--cuda-capture", action="store_true", help="Nsight cudaProfilerApi capture around workload")
    parser.add_argument("--input-bundle", help="Trusted torch.save list of mapped single-scene batches; bypass dataset loading")
    parser.add_argument("--save-first-outputs", action="store_true", help="Save CPU outputs after timing, for later parity comparisons")
    parser.add_argument("--observe-generation", action="store_true", help="Instrument first-token time and decode rate; adds per-token CPU delivery")
    parser.add_argument("--fast-decoder-attention", action=argparse.BooleanOptionalAction, default=None, help="Override the configured decoder backend")
    parser.add_argument("--prepare-scene", action="store_true", help="Prepare frozen visual features once per scene, outside query timing")
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if min(args.scenes, args.queries, args.repeats) < 1 or args.warmup < 0:
        parser.error("scenes, queries, repeats must be positive; warmup must be nonnegative")
    if args.scene_start < 0 or (args.scene_start and not args.input_bundle):
        parser.error("scene-start must be nonnegative and requires an input bundle")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.engine import default_argument_parser
    from train import Trainer, setup
    from qwen3d.utils.profiling import memory_state, profiled, stage

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(0)
    cfg_args = default_argument_parser().parse_args([
        "--config-file", args.config_file, "--eval-only",
        *args.opts, "USE_WANDB", "False", "OUTPUT_DIR", str(out),
        "DATASETS.TEST", repr((args.dataset,)), "SOLVER.TEST_IMS_PER_BATCH", "1",
        "DATALOADER.NUM_WORKERS", "0", "SEED", str(args.seed),
    ])
    cfg = setup(cfg_args)
    fast_decoder = (cfg.INFERENCE.FAST_DECODER_ATTENTION if args.fast_decoder_attention is None
                    else args.fast_decoder_attention)
    if not cfg.MODEL.WEIGHTS:
        raise ValueError("MODEL.WEIGHTS must identify the trained Qwen3D checkpoint")
    (out / "resolved_config.yaml").write_text(cfg.dump())
    manifest = {
        "args": vars(args), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "profile_environment": {k: v for k, v in os.environ.items() if k.startswith("QWEN3D_PROFILE")},
        "timing": "CUDA-synchronized wall time; component ranges remain asynchronous",
        "baseline": "original comparison recomputes scene features on every forward",
        "resident_visual_cache": args.prepare_scene,
        "decoder_attention_mode": "fused opt-in" if fast_decoder else "reference",
        "input_inventory": "logical tensor bytes may count shared storage multiple times",
        "cpu_threads": torch.get_num_threads(),
        "runtime_environment": {k: os.environ.get(k) for k in (
            "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF",
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TOKENIZERS_PARALLELISM",
        )},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    generation_observation = {}
    if args.observe_generation:
        from transformers.generation.streamers import BaseStreamer

        class TokenObserver(BaseStreamer):
            def __init__(self):
                self.prompt = True
                self.count = 0
                self.first = None
                self.last = None
                self.started = time.perf_counter()

            def put(self, value):
                if self.prompt:
                    self.prompt = False
                    return
                now = time.perf_counter()
                if self.first is None:
                    self.first = now
                    generation_observation["first_token_wall_ms"] = (now - generation_observation["request_started"]) * 1000
                    generation_observation["generation_only_first_token_ms"] = (now - self.started) * 1000
                self.last = now
                self.count += value.numel()

            def end(self):
                generation_observation["generated_tokens_including_eos"] = self.count
                if self.count > 1 and self.last > self.first:
                    generation_observation["decode_tokens_per_second"] = (self.count - 1) / (self.last - self.first)

    (out / "source.patch").write_text(subprocess.check_output(["git", "diff"], text=True))
    changed = subprocess.check_output(["git", "diff", "--name-only"], text=True).splitlines()
    source_files = sorted(set(changed + ["tools/profile_inference.py", "qwen3d/utils/profiling.py", "qwen3d/utils/scene_cache.py"]))
    manifest["source_sha256"] = {}
    for file in source_files:
        source = Path(file)
        if source.is_file():
            destination = out / "source" / file
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            manifest["source_sha256"][file] = hashlib.sha256(source.read_bytes()).hexdigest()
    started = time.perf_counter()
    with stage("setup.model_and_checkpoint"):
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
        model.eval()
        model.set_fast_decoder_attention(fast_decoder)
    torch.cuda.synchronize()
    manifest["model_load_seconds"] = time.perf_counter() - started
    manifest["after_model_load"] = memory_state()
    if Path(cfg.MODEL.WEIGHTS).is_file():
        manifest["checkpoint_sha256"] = file_sha256(cfg.MODEL.WEIGHTS)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.observe_generation:
        original_generate = model.qwen_model.generate

        def observed_generate(*positional, **kwargs):
            kwargs["streamer"] = TokenObserver()
            return original_generate(*positional, **kwargs)

        model.qwen_model.generate = observed_generate

    # Capture actual intermediate sequence/mask shapes without tensor reductions or D2H copies.
    shape_stream = open(out / "shapes.jsonl", "w")
    handles = []
    if os.environ.get("QWEN3D_PROFILE") == "1":
        for name, module in model.named_modules():
            if name in {"qwen_model", "qwen_model.base_model.model", "connector", "text_connector", "mask_decoder", "visual"} or name.endswith(".visual"):
                def capture(module, positional, kwargs, module_name=name):
                    shape_stream.write(json.dumps({"module": module_name, "tensors": tensor_inventory([positional, kwargs])}) + "\n")
                    shape_stream.flush()
                handles.append(module.register_forward_pre_hook(capture, with_kwargs=True))

    if args.input_bundle:
        # Only accept bundles created by our own preparation scripts: pickle can execute code.
        loader = iter(torch.load(
            args.input_bundle, map_location="cpu", weights_only=False, mmap=True,
        )[args.scene_start:])
        manifest["input_bundle_sha256"] = file_sha256(args.input_bundle)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    else:
        loader = iter(Trainer.build_test_loader(cfg, args.dataset))
    if os.environ.get("QWEN3D_PROFILE") == "1":
        import libs.pointops2.functions.pointops as pointops
        for name in ("knnquery", "interpolation", "interpolation2"):
            setattr(pointops, name, profiled(f"pointops.{name}")(getattr(pointops, name)))
    dtype = getattr(torch, cfg.SOLVER.AMP.DTYPE)
    metrics = open(out / "queries.jsonl", "w")
    # A separate memory run is deliberately intrusive; do not use its latency as the baseline.
    if args.memory_history:
        torch.cuda.memory._record_memory_history(max_entries=100000)
    profiler = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True, profile_memory=True, with_stack=True,
    ) if args.torch_trace else contextlib.nullcontext()

    def run(batch, scene, query, iteration, phase):
        prepared = containers_copy(batch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = memory_state()
        start = time.perf_counter()
        generation_observation.clear()
        generation_observation["request_started"] = start
        try:
            with stage(f"request/{phase}/scene_{scene}/query_{query}/repeat_{iteration}"):
                result = model(prepared)
            torch.cuda.synchronize()
        except torch.cuda.OutOfMemoryError:
            metrics.write(json.dumps({"scene": scene, "query": query, "phase": phase, "status": "oom", "memory": memory_state()}) + "\n")
            metrics.flush()
            if args.memory_history:
                torch.cuda.memory._dump_snapshot(str(out / "oom_snapshot.pickle"))
            raise
        elapsed = time.perf_counter() - start
        row = {"scene": scene, "query": query, "iteration": iteration, "phase": phase,
               "status": "ok", "wall_ms": elapsed * 1000, "memory_before": before,
               "memory_after": memory_state(), "output_tensors": tensor_inventory(result)}
        row.update({k: v for k, v in generation_observation.items() if k != "request_started"})
        # Grounding and generation can return (text, results); record generated text length separately.
        if isinstance(result, tuple) and isinstance(result[0], (str, list)):
            row["generated_text"] = result[0]
        if args.save_first_outputs and phase == "first_call":
            torch.save(outputs_to_cpu(result), out / f"output_scene_{scene}_query_{query}.pt")
        del result, prepared
        torch.cuda.synchronize()
        row["memory_after_output_release"] = memory_state()
        metrics.write(json.dumps(row) + "\n")
        metrics.flush()
        print(json.dumps({k: row[k] for k in ("scene", "query", "iteration", "phase", "wall_ms")}), flush=True)

    try:
        if args.cuda_capture:
            torch.cuda.profiler.start()
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype), profiler:
            for scene in range(args.scenes):
                start = time.perf_counter()
                with stage("input.next_scene"):
                    try:
                        batch = next(loader)
                    except StopIteration:
                        break
                (out / f"input_{scene}.json").write_text(json.dumps({
                    "load_ms": (time.perf_counter() - start) * 1000,
                    "tensors": tensor_inventory(batch),
                    "scene_metadata": [{
                        "dataset_name": sample.get("dataset_name"),
                        "file_name": sample.get("file_name"),
                        "frame_count": len(sample.get("images", [])),
                        "feature_grid_h": sample.get("new_h"),
                        "feature_grid_w": sample.get("new_w"),
                        "reference_count": len(sample.get("sr3d_data", [])),
                        "do_generate": sample.get("do_generate", False),
                        "generate_only": sample.get("generate_only", False),
                        "image_grid_thw": [g.tolist() for g in sample.get("qwen_grid_thw", []) if g.device.type == "cpu"],
                    } for sample in batch],
                }, indent=2))
                if len(batch) != 1:
                    raise ValueError("Harness requires exactly one scene per batch")
                if args.prepare_scene:
                    torch.cuda.synchronize()
                    preparation_start = time.perf_counter()
                    batch = model.prepare_scene(batch)
                    torch.cuda.synchronize()
                    cached = batch[0]["_prepared_visual_scene"].features
                    metrics.write(json.dumps({"kind": "scene_preparation", "scene": scene,
                        "wall_ms": (time.perf_counter() - preparation_start) * 1000,
                        "resident_visual_bytes": cached.numel() * cached.element_size(),
                        "memory_after": memory_state()}) + "\n")
                    del cached
                refs = batch[0].get("sr3d_data")
                query_batches = []
                if refs:
                    for ref in refs[:args.queries]:
                        query_batches.append([{**batch[0], "sr3d_data": [copy.deepcopy(ref)]}])
                else:
                    query_batches = [batch]
                for query, query_batch in enumerate(query_batches):
                    caption = query_batch[0].get("sr3d_data", [{}])[0].get("text_caption", "")
                    metrics.write(json.dumps({"kind": "query_identity", "scene": scene, "query": query,
                                              "caption_sha256": hashlib.sha256(caption.encode()).hexdigest()}) + "\n")
                    run(query_batch, scene, query, 0, "first_call")
                    for iteration in range(args.warmup):
                        run(query_batch, scene, query, iteration, "warmup")
                    for iteration in range(args.repeats):
                        run(query_batch, scene, query, iteration, "measured")
                # Avoid keeping the previous scene live while loading the next.
                del query_batch, query_batches, batch
        if args.torch_trace:
            profiler.export_chrome_trace(str(out / "torch_trace.json"))
            (out / "operators.txt").write_text(profiler.key_averages().table(sort_by="self_device_time_total", row_limit=100))
    finally:
        if args.cuda_capture:
            torch.cuda.profiler.stop()
        if args.memory_history:
            torch.cuda.memory._dump_snapshot(str(out / "memory_snapshot.pickle"))
            torch.cuda.memory._record_memory_history(enabled=None)
        for handle in handles:
            handle.remove()
        shape_stream.close()
        metrics.close()
        manifest["cpu_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
