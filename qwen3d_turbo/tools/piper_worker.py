"""Persistent Piper text-to-speech worker for live_ask.py: one JSON line {"text", "out"} in, one line "ok" or "error ..." out.

    PIPER_PYTHON tools/piper_worker.py VOICE.onnx

Runs in its own environment with piper-tts (tested with 1.9.0), on the CPU.
"""
import json
import os
import sys
import wave

os.environ.setdefault("OMP_NUM_THREADS", "4")
from piper import PiperVoice  # noqa: E402

voice = PiperVoice.load(sys.argv[1])
print("ready", flush=True)
for line in sys.stdin:
    try:
        job = json.loads(line)
        with wave.open(job["out"], "wb") as w:
            voice.synthesize_wav(job["text"], w)
        print("ok", flush=True)
    except Exception as e:
        print("error " + repr(e).replace("\n", " "), flush=True)
