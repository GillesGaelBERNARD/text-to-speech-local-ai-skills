#!/usr/bin/env python3
"""Measure cold time-to-first streamed audio for legacy and optimized Pocket."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from benchmark_pocket import ProcessTreeMonitor, matching_tts_processes, wait_for_idle
from benchmark_privacy import (
    portable_path,
    sanitized_environment,
    scrub_local_text,
)

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "examples/emily/prompts/neutral.txt"
LEGACY_PROBE = r"""
import json
import sys
import time
from pathlib import Path

started = time.perf_counter()
import torch
from pocket_tts import TTSModel

torch.manual_seed(int(sys.argv[3]))
model = TTSModel.load_model(language="english")
model.to("cpu").eval()
state = model.get_state_for_audio_prompt(Path(sys.argv[1]))
text = Path(sys.argv[2]).read_text(encoding="utf-8-sig").strip()
first = None
samples = 0
for chunk in model.generate_audio_stream(state, text):
    if first is None:
        first = time.perf_counter() - started
    samples += int(chunk.numel())
print("LEGACY_TTFA_JSON:" + json.dumps({
    "ttfa_seconds": first,
    "stream_wall_seconds": time.perf_counter() - started,
    "audio_seconds": samples / model.sample_rate,
}))
"""


def run_legacy(args: argparse.Namespace) -> dict[str, object]:
    if not args.voice_state or not args.voice_state.is_file():
        raise FileNotFoundError("--voice-state is required for the legacy TTFA probe.")
    wait_for_idle()
    command = [
        str(args.legacy_python),
        "-c",
        LEGACY_PROBE,
        str(args.voice_state),
        str(PROMPT),
        str(args.seed),
    ]
    environment = sanitized_environment()
    environment.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONNOUSERSITE="1",
    )
    environment.pop("PYTHONPATH", None)
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    with ProcessTreeMonitor(process.pid, Path("__no_output__"), started) as monitor:
        stdout, stderr = process.communicate(timeout=args.timeout)
    if process.returncode:
        raise RuntimeError(f"Legacy TTFA probe failed:\n{stdout}\n{stderr}")
    line = next(
        value for value in stdout.splitlines() if value.startswith("LEGACY_TTFA_JSON:")
    )
    result = json.loads(line.split(":", 1)[1])
    result.update(
        backend="legacy-python",
        parent_wall_seconds=time.perf_counter() - started,
        resources=monitor.summary(),
    )
    return result


def run_optimized(args: argparse.Namespace) -> dict[str, object]:
    wait_for_idle()
    script = ROOT / "skills/local-voice-tts/scripts/pocket_native.py"
    command = [
        str(args.controller_python),
        str(script),
        "--text-file",
        str(PROMPT),
        "--stream",
        "--seed",
        str(args.seed),
        "--lsd-steps",
        "2",
    ]
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=sanitized_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    with ProcessTreeMonitor(process.pid, Path("__no_output__"), started) as monitor:
        first = process.stdout.read(2)
        ttfa = time.perf_counter() - started
        remainder = process.stdout.read()
        stderr = process.stderr.read() if process.stderr else b""
        returncode = process.wait(timeout=args.timeout)
    if returncode or len(first) != 2:
        raise RuntimeError(
            "Optimized TTFA probe failed: " + stderr.decode("utf-8", "replace")
        )
    pcm_bytes = len(first) + len(remainder)
    result: dict[str, object] = {
        "backend": "optimized-native",
        "ttfa_seconds": ttfa,
        "stream_wall_seconds": time.perf_counter() - started,
        "audio_seconds": pcm_bytes / 2 / 24000,
        "pcm_bytes": pcm_bytes,
        "resources": monitor.summary(),
        "stderr": scrub_local_text(stderr.decode("utf-8", "replace"), ROOT),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-python", type=Path, required=True)
    parser.add_argument("--controller-python", type=Path, required=True)
    parser.add_argument("--voice-state", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=593)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    results = [run_legacy(args), run_optimized(args)]
    if matching_tts_processes():
        raise RuntimeError(
            f"TTFA probes left processes running: {matching_tts_processes()}"
        )
    report = {
        "prompt": portable_path(PROMPT, ROOT),
        "condition": "fresh process per probe; no resident Pocket service",
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
