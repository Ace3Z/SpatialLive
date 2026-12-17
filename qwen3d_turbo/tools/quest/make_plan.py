"""Writes the Quest experiment plan (variants per sequence, plan_main.json) used by tools/quest_experiments.py."""
import json
import sys
from pathlib import Path

SCENES = {
    "office_desk_01": {
        "queries": ["the chair", "the keyboard", "the monitor", "the mouse", "the plant", "the trash bin", "the notebook"],
        "qa": ["What objects are on the desk?", "How many monitors are there?", "What color is the chair?",
               "Is there a plant on the desk?", "Where is the trash bin?", "Could a laptop fit on the desk?"],
    },
    "kitchen_sink_01": {
        "queries": ["the sink", "the kettle", "the cutting board", "the dish rack", "the wooden bowl", "the dishwasher", "the bottles"],
        "qa": ["What is next to the sink?", "Is there a kettle in the kitchen?", "What is leaning against the wall?",
               "How many bowls are there?", "Where is the dishwasher?", "Could a large pot fit in the sink?"],
    },
    "kitchen_coffee_01": {
        "queries": ["the coffee machine", "the coffee grinder", "the cups", "the kettle", "the oranges", "the red crate", "the green towel"],
        "qa": ["What is on the counter?", "How many cups are on the coffee machine?", "What color is the towel?",
               "Is there fruit on the counter?", "Where is the grinder?", "Is there space on the counter for another machine?"],
    },
}

VARIANTS = [  # name suffix, settings (reference = 32 views, 448 px, 5 cm, clean poses)
    ("ref", {}),
    ("n8", {"frames": 8}), ("n16", {"frames": 16}), ("n64", {"frames": 64}), ("n96", {"frames": 96}),
    ("win25", {"window_end": 0.25}), ("win50", {"window_end": 0.5}),
    ("rot1", {"rot_deg": 1.0}), ("rot3", {"rot_deg": 3.0}), ("trans2", {"trans_m": 0.02}), ("trans5", {"trans_m": 0.05}),
    ("dt-33", {"time_offset_ms": -33}), ("dt+33", {"time_offset_ms": 33}), ("dt+100", {"time_offset_ms": 100}),
    ("le336", {"long_edge": 336}), ("le640", {"long_edge": 640}),
]


def plan(names):
    out = []
    for seq, spec in SCENES.items():
        for suffix, extra in VARIANTS:
            if suffix not in names:
                continue
            v = {"name": f"{seq}__{suffix}", "sequence": seq, "group": suffix, "frames": 32, "long_edge": 448, "voxel": 0.05,
                 "queries": spec["queries"], **extra}
            if suffix == "ref":
                v["qa"] = spec["qa"]
            out.append(v)
    return {"variants": out}


if __name__ == "__main__":
    d = Path(sys.argv[1])
    d.mkdir(parents=True, exist_ok=True)
    (d / "plan_main.json").write_text(json.dumps(plan([s for s, _ in VARIANTS]), indent=2))
    print("wrote", d)
