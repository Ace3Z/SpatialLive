"""Method B (Qwen-3D + SAM 3) and EdgeTAM on the Quest sequences: tools/online_chain.py with the 7 queries of
tools/quest/make_plan.py, asked on the last frame of the walk and on its middle frame.

    python tools/quest/run_chain.py --seq outputs/quest_cvprw/seq --out outputs/quest_cvprw/chain \
        --sam-python <SAM env>/bin/python [--qwen-python .venv/bin/python] [--weights ckpts/qwen3d_3b.pth] \
        [--scenes office_desk_01,...] [--chain tools/online_chain.py] [-- extra online_chain.py arguments, e.g. --parallel]

--seq holds the exports of tools/quest/export_sequence.py. Per scene: OUT/<scene>/asks.json (question k -> frame, query,
setting), OUT/<scene>/chain.jsonl (online_chain.py's JSON line per question: B's branch, the tracker's start, ms to
Qwen-3D's top 5, to B's mask and to the first tracked mask), OUT/<scene>/<k>/ (its files) and OUT/<scene>/run.json (wall
time of the whole run, models and per-sequence work included). Run with one visible GPU: Qwen-3D's worker then shares it.
--chain points at another checkout's online_chain.py to compare.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_plan import SCENES  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sam-python", type=Path, required=True)
    ap.add_argument("--qwen-python", type=Path, default=TOOLS.parent / ".venv/bin/python")
    ap.add_argument("--weights", type=Path, default=TOOLS.parent / "ckpts/qwen3d_3b.pth")
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--settings", default="last,mid", help="question frames: last (end of the walk), mid (its middle)")
    ap.add_argument("--chain", type=Path, default=TOOLS / "online_chain.py")
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    for scene in args.scenes.split(","):
        n = json.loads((args.seq / scene / "export.json").read_text())["frames"]
        frames = {"last": n - 1, "mid": n // 2}
        asks = [{"frame": frames[s], "query": q, "setting": s} for s in args.settings.split(",") for q in SCENES[scene]["queries"]]
        out = (args.out / scene).resolve()
        out.mkdir(parents=True, exist_ok=True)
        (out / "asks.json").write_text(json.dumps(asks, indent=2))
        cmd = [str(args.sam_python.absolute()), "-I", str(args.chain.resolve()), str((args.seq / scene / scene).resolve()),
               "--weights", str(args.weights.resolve()), "--qwen-python", str(args.qwen_python.absolute()), "--out", str(out), *extra]
        for a in asks:
            cmd += ["--ask", str(a["frame"]), a["query"]]
        t = time.perf_counter()
        with open(out / "chain.jsonl", "w") as log, open(out / "chain.log", "w") as err:
            rc = subprocess.run(cmd, stdout=log, stderr=err, cwd=args.chain.resolve().parents[1], env=dict(os.environ)).returncode
        (out / "run.json").write_text(json.dumps({"returncode": rc, "wall_s": time.perf_counter() - t, "cmd": cmd}, indent=2))
        print(scene, "exit", rc, f"{time.perf_counter() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
