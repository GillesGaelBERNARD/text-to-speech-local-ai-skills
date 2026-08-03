#!/usr/bin/env python3
"""Benchmark the three Emily Chatterbox cases as isolated real-world tasks.

Each case is a fresh OS process.  The runner waits for the GPU and TTS process
set to become idle before starting, measures process-start-to-delivered-file
wall time, then verifies that the model has exited before moving to the next
case.  Long text stays inside one process, so its internal chunks share a model.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf

from benchmark_privacy import sanitized_environment


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("neutral", ROOT / "examples/emily/prompts/neutral.txt", "neutral voice identity"),
    (
        "expressive",
        ROOT / "examples/emily/prompts/expressive_chatterbox.txt",
        "gasp, chuckle, and laugh tags",
    ),
    ("long", ROOT / "examples/emily/prompts/long.txt", "long-form continuity"),
)


def nvidia_sample() -> dict[str, float]:
    command = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.current.sm",
        "--format=csv,noheader,nounits",
        "--id=0",
    ]
    startupinfo = None
    if hasattr(subprocess, "STARTUPINFO"):
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    try:
        completed = subprocess.run(
            command,
            env=sanitized_environment(),
            capture_output=True,
            check=True,
            text=True,
            timeout=2,
            startupinfo=startupinfo,
        )
        fields = [
            float(value.strip())
            for value in completed.stdout.splitlines()[0].split(",")
        ]
        return dict(zip(("gpu", "memory", "power", "temperature", "clock"), fields))
    except (FileNotFoundError, IndexError, subprocess.SubprocessError, ValueError):
        return {}


def matching_processes() -> list[int]:
    matches: list[int] = []
    for process in psutil.process_iter(("pid", "name", "cmdline")):
        try:
            if process.info["pid"] == os.getpid():
                continue
            name = str(process.info.get("name") or "").lower()
            command = " ".join(process.info.get("cmdline") or ()).lower()
            if name == "crispasr.exe" or (
                "local-voice-tts" in command and "speak.py" in command
            ):
                matches.append(int(process.info["pid"]))
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return matches


def wait_for_idle(
    memory_ceiling_mb: float, timeout: float = 45.0
) -> tuple[dict[str, float], float]:
    started = time.perf_counter()
    consecutive = 0
    last: dict[str, float] = {}
    while time.perf_counter() - started < timeout:
        last = nvidia_sample()
        quiet = (
            not matching_processes()
            and last.get("gpu", 0.0) <= 5.0
            and last.get("memory", 0.0) <= memory_ceiling_mb
        )
        consecutive = consecutive + 1 if quiet else 0
        if consecutive >= 3:
            return last, time.perf_counter() - started
        time.sleep(0.5)
    raise TimeoutError(
        f"Device did not become idle; GPU={last}, TTS processes={matching_processes()}"
    )


class Monitor:
    def __init__(self, output: Path, started: float, interval: float = 0.2) -> None:
        self.output = output
        self.started = started
        self.interval = interval
        self.samples: list[dict[str, float]] = []
        self.first_bytes: float | None = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "Monitor":
        psutil.cpu_percent(interval=None)
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join(timeout=2)

    def _run(self) -> None:
        while not self.stop.is_set():
            sample = {
                "cpu": float(psutil.cpu_percent(interval=None)),
                **nvidia_sample(),
            }
            self.samples.append(sample)
            if (
                self.first_bytes is None
                and self.output.is_file()
                and self.output.stat().st_size
            ):
                self.first_bytes = time.perf_counter() - self.started
            self.stop.wait(self.interval)

    def summary(self) -> dict[str, float | int]:
        def values(key: str) -> list[float]:
            return [row[key] for row in self.samples if key in row]

        def average(key: str) -> float:
            rows = values(key)
            return statistics.fmean(rows) if rows else 0.0

        def maximum(key: str) -> float:
            return max(values(key), default=0.0)

        return {
            "samples": len(self.samples),
            "cpu_system_avg_percent": average("cpu"),
            "cpu_system_max_percent": maximum("cpu"),
            "gpu_avg_percent": average("gpu"),
            "gpu_max_percent": maximum("gpu"),
            "gpu_memory_max_mb": maximum("memory"),
            "gpu_power_avg_w": average("power"),
            "gpu_power_max_w": maximum("power"),
            "gpu_temperature_max_c": maximum("temperature"),
            "gpu_clock_avg_mhz": average("clock"),
        }


def audio_stats(path: Path) -> dict[str, float | bool | str]:
    audio, sample_rate = sf.read(path, dtype="float32")
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    safe = np.nan_to_num(samples)
    finite = bool(np.isfinite(samples).all())
    rms = float(np.sqrt(np.mean(np.square(safe)))) if safe.size else 0.0
    clipped = float(np.mean(np.abs(safe) >= 0.999) * 100) if safe.size else 0.0
    return {
        "audio_seconds": len(audio) / sample_rate,
        "sample_rate": int(sample_rate),
        "peak": float(np.max(np.abs(safe))) if safe.size else 0.0,
        "rms": rms,
        "clipped_percent": clipped,
        "finite": finite,
        "note": (
            "signal checks passed; compare identity, expression, and continuity by ear"
            if finite and rms >= 0.001 and clipped <= 0.1
            else "review output: signal validation failed"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--runtime", type=Path, default=None, help="CrispASR executable override."
    )
    parser.add_argument("--quant", choices=("q8", "q4"), default="q8")
    parser.add_argument("--seed", type=int, default=593)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "examples/emily/benchmarks"
    )
    parser.add_argument(
        "--report", type=Path, default=ROOT / "examples/emily/optimized-benchmark.json"
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    script = ROOT / "skills/local-voice-tts/scripts/speak.py"
    voice = ROOT / "skills/local-voice-tts/assets/emily_chatterbox_voice.gguf"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = sanitized_environment()
    if args.runtime:
        environment["LOCAL_VOICE_TTS_CRISPASR"] = str(
            args.runtime.expanduser().resolve()
        )
    environment.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONUNBUFFERED="1",
    )
    initial = nvidia_sample()
    memory_ceiling = initial.get("memory", 0.0) + 96.0
    runs: list[dict[str, Any]] = []

    for name, prompt, complexity in CASES:
        output = args.output_dir / f"{name}_chatterbox_optimized.mp3"
        output.unlink(missing_ok=True)
        before, pre_idle = wait_for_idle(memory_ceiling)
        command = [
            str(args.python),
            str(script),
            "--engine",
            "chatterbox",
            "--text-file",
            str(prompt),
            "--voice-state",
            str(voice),
            "--output",
            str(output),
            "--quant",
            args.quant,
            "--seed",
            str(args.seed),
        ]
        print(f"START {name}: fresh process; idle={before}", flush=True)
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
        with Monitor(output, started) as monitor:
            try:
                stdout, stderr = process.communicate(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
                raise TimeoutError(f"{name} exceeded {args.timeout:.0f}s")
        wall = time.perf_counter() - started
        if process.returncode:
            raise RuntimeError(f"{name} failed ({process.returncode}): {stderr}")
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f"{name} returned no delivered file")
        quality = audio_stats(output)
        after, release = wait_for_idle(memory_ceiling)
        if matching_processes():
            raise RuntimeError(
                f"TTS process remained after {name}: {matching_processes()}"
            )
        audio_seconds = float(quality["audio_seconds"])
        run = {
            "case": name,
            "complexity": complexity,
            "prompt_chars": len(prompt.read_text(encoding="utf-8-sig").strip()),
            "wall_seconds": wall,
            "time_to_first_delivered_bytes_seconds": monitor.first_bytes or wall,
            "audio_seconds": audio_seconds,
            "cold_rtf": wall / audio_seconds,
            "cold_realtime_x": audio_seconds / wall,
            "file_bytes": output.stat().st_size,
            "output": output.relative_to(ROOT).as_posix(),
            "pre_idle_wait_seconds": pre_idle,
            "release_wait_seconds": release,
            "idle_gpu_memory_before_mb": before.get("memory", 0.0),
            "idle_gpu_memory_after_mb": after.get("memory", 0.0),
            "resources": monitor.summary(),
            "quality": quality,
        }
        runs.append(run)
        report = {
            "environment": {
                "os": "Windows 11",
                "cpu": "AMD Ryzen 9 5900HS",
                "gpu": "NVIDIA RTX 3050 Ti Laptop 4 GB",
                "ram_gb": 32,
                "condition": "one fresh process per case; no resident model between cases",
            },
            "backend": f"native Chatterbox Turbo {args.quant.upper()}",
            "runs": runs,
        }
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            f"DONE {name}: wall={wall:.3f}s audio={audio_seconds:.3f}s "
            f"cold_x={audio_seconds / wall:.3f} VRAM={run['resources']['gpu_memory_max_mb']:.0f}MB",
            flush=True,
        )

    total_wall = sum(float(row["wall_seconds"]) for row in runs)
    total_audio = sum(float(row["audio_seconds"]) for row in runs)
    report["summary"] = {
        "tasks": len(runs),
        "total_wall_seconds": total_wall,
        "total_audio_seconds": total_audio,
        "aggregate_cold_realtime_x": total_audio / total_wall,
        "peak_gpu_memory_mb": max(
            float(row["resources"]["gpu_memory_max_mb"]) for row in runs
        ),
        "total_file_bytes": sum(int(row["file_bytes"]) for row in runs),
    }

    # Separate cold streaming probe. It is intentionally not part of the
    # three-file aggregate because raw PCM playback and atomic MP3 delivery are
    # different product conditions.
    before, pre_idle = wait_for_idle(memory_ceiling)
    stream_command = [
        str(args.python),
        str(script),
        "--engine",
        "chatterbox",
        "--text-file",
        str(CASES[0][1]),
        "--voice-state",
        str(voice),
        "--quant",
        args.quant,
        "--seed",
        str(args.seed),
        "--stream",
    ]
    started = time.perf_counter()
    chunks: list[bytes] = []
    first_audio_at: list[float] = []
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stream_log:
        process = subprocess.Popen(
            stream_command,
            cwd=ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=stream_log,
        )

        def read_stream() -> None:
            assert process.stdout is not None
            while True:
                chunk = process.stdout.read(4096)
                if not chunk:
                    break
                if not first_audio_at:
                    first_audio_at.append(time.perf_counter() - started)
                chunks.append(chunk)

        reader = threading.Thread(target=read_stream, daemon=True)
        reader.start()
        with Monitor(ROOT / "work/stream-probe-does-not-exist", started) as monitor:
            try:
                process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise TimeoutError("Cold streaming probe timed out")
        reader.join(timeout=5)
        wall = time.perf_counter() - started
        stream_log.seek(0)
        stream_stderr = stream_log.read().strip()
    if process.returncode:
        raise RuntimeError(
            f"Cold streaming probe failed ({process.returncode}): {stream_stderr}"
        )
    raw_bytes = sum(len(chunk) for chunk in chunks)
    if not first_audio_at or not raw_bytes:
        raise RuntimeError("Cold streaming probe returned no PCM audio")
    after, release = wait_for_idle(memory_ceiling)
    report["streaming_probe"] = {
        "case": "neutral",
        "condition": "separate cold process; raw 24 kHz mono s16le PCM",
        "cold_ttfa_seconds": first_audio_at[0],
        "wall_seconds": wall,
        "audio_seconds": raw_bytes / 2 / 24000,
        "raw_pcm_bytes": raw_bytes,
        "pre_idle_wait_seconds": pre_idle,
        "release_wait_seconds": release,
        "idle_gpu_memory_before_mb": before.get("memory", 0.0),
        "idle_gpu_memory_after_mb": after.get("memory", 0.0),
        "resources": monitor.summary(),
    }
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "streaming_probe": report["streaming_probe"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
