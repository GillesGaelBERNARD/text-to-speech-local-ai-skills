#!/usr/bin/env python3
"""Benchmark the three Emily Pocket cases as separate, cold real-world tasks.

Every case launches a fresh controller/inference process and waits for it to
exit after the complete MP3 is delivered.  Long-form sentence chunks remain
inside that one task and therefore share one model load and voice KV cache.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import soundfile as sf

from benchmark_privacy import portable_path, sanitized_environment, scrub_local_text

ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("neutral", ROOT / "examples/emily/prompts/neutral.txt", "neutral identity"),
    (
        "expressive",
        ROOT / "examples/emily/prompts/expressive_pocket.txt",
        "expressive wording and punctuation",
    ),
    ("long", ROOT / "examples/emily/prompts/long.txt", "long-form continuity"),
)


def matching_tts_processes() -> list[dict[str, Any]]:
    own_pid = os.getpid()
    matches: list[dict[str, Any]] = []
    for process in psutil.process_iter(("pid", "name", "cmdline")):
        try:
            if process.info["pid"] == own_pid:
                continue
            name = str(process.info.get("name") or "").casefold()
            command = " ".join(process.info.get("cmdline") or ()).casefold()
            is_python = name in {"python.exe", "pythonw.exe", "python"}
            if name == "pocket-tts.exe" or (
                is_python
                and "local-voice-tts" in command
                and ("speak.py" in command or "pocket_native.py" in command)
            ):
                matches.append(
                    {
                        "pid": int(process.info["pid"]),
                        "name": name,
                        "command": command,
                    }
                )
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return matches


def wait_for_idle(timeout: float = 60.0) -> tuple[float, float]:
    started = time.perf_counter()
    consecutive = 0
    last_cpu = 100.0
    psutil.cpu_percent(interval=None)
    while time.perf_counter() - started < timeout:
        last_cpu = float(psutil.cpu_percent(interval=0.25))
        consecutive = consecutive + 1 if not matching_tts_processes() else 0
        if consecutive >= 3:
            return time.perf_counter() - started, last_cpu
    raise TimeoutError(f"Pocket processes did not exit: {matching_tts_processes()}")


class ProcessTreeMonitor:
    def __init__(self, pid: int, output: Path, started: float, interval: float = 0.1):
        self.pid = pid
        self.output = output
        self.started = started
        self.interval = interval
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.samples: list[dict[str, float]] = []
        self.known: dict[int, psutil.Process] = {}
        self.first_output_bytes_seconds: float | None = None

    def __enter__(self) -> ProcessTreeMonitor:
        psutil.cpu_percent(interval=None)
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join(timeout=2)

    def _processes(self) -> list[psutil.Process]:
        try:
            root = psutil.Process(self.pid)
            processes = [root, *root.children(recursive=True)]
        except psutil.NoSuchProcess:
            processes = []
        active: list[psutil.Process] = []
        for process in processes:
            try:
                if process.pid not in self.known:
                    process.cpu_percent(interval=None)
                    self.known[process.pid] = process
                active.append(self.known[process.pid])
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue
        return active

    def _run(self) -> None:
        while not self.stop.is_set():
            rss = 0
            cpu = 0.0
            for process in self._processes():
                try:
                    rss += process.memory_info().rss
                    cpu += process.cpu_percent(interval=None)
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    continue
            self.samples.append(
                {
                    "system_cpu": float(psutil.cpu_percent(interval=None)),
                    "process_tree_cpu": cpu,
                    "process_tree_rss_mb": rss / (1024 * 1024),
                }
            )
            if (
                self.first_output_bytes_seconds is None
                and self.output.is_file()
                and self.output.stat().st_size
            ):
                self.first_output_bytes_seconds = time.perf_counter() - self.started
            self.stop.wait(self.interval)

    def summary(self) -> dict[str, float | int | None]:
        def values(key: str) -> list[float]:
            return [row[key] for row in self.samples]

        def average(key: str) -> float:
            rows = values(key)
            return statistics.fmean(rows) if rows else 0.0

        def maximum(key: str) -> float:
            return max(values(key), default=0.0)

        return {
            "samples": len(self.samples),
            "system_cpu_avg_percent": average("system_cpu"),
            "system_cpu_max_percent": maximum("system_cpu"),
            "process_tree_cpu_avg_percent": average("process_tree_cpu"),
            "process_tree_cpu_max_percent": maximum("process_tree_cpu"),
            "process_tree_peak_rss_mb": maximum("process_tree_rss_mb"),
            "first_output_bytes_seconds": self.first_output_bytes_seconds,
        }


def audio_stats(path: Path) -> dict[str, float | bool]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.asarray(audio, dtype=np.float32).mean(axis=1)
    finite = bool(np.isfinite(mono).all())
    safe = np.nan_to_num(mono)
    return {
        "audio_seconds": len(mono) / sample_rate,
        "sample_rate": int(sample_rate),
        "peak": float(np.max(np.abs(safe))) if safe.size else 0.0,
        "rms": float(np.sqrt(np.mean(np.square(safe)))) if safe.size else 0.0,
        "clipped_percent": (
            float(np.mean(np.abs(safe) >= 0.999) * 100) if safe.size else 0.0
        ),
        "finite": finite,
    }


def build_command(args: argparse.Namespace, prompt: Path, output: Path) -> list[str]:
    script_root = ROOT / "skills/local-voice-tts/scripts"
    if args.backend == "legacy-python":
        if not args.voice_state or not args.voice_state.is_file():
            raise FileNotFoundError(
                "--voice-state is required for the legacy baseline."
            )
        return [
            str(args.legacy_python),
            str(script_root / "speak.py"),
            "--engine",
            "pocket",
            "--text-file",
            str(prompt),
            "--voice-state",
            str(args.voice_state),
            "--output",
            str(output),
            "--seed",
            str(args.seed),
        ]
    command = [
        str(args.controller_python),
        str(script_root / "pocket_native.py"),
        "--engine",
        "pocket",
        "--text-file",
        str(prompt),
        "--output",
        str(output),
        "--seed",
        str(args.seed),
        "--lsd-steps",
        str(args.lsd_steps),
    ]
    if args.reference:
        command.extend(["--reference", str(args.reference), "--confirm-voice-rights"])
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("legacy-python", "optimized-native"), required=True
    )
    parser.add_argument("--legacy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--controller-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--voice-state", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional custom reference; omitted to use setup-prepared CC0 Emily.",
    )
    parser.add_argument("--seed", type=int, default=593)
    parser.add_argument("--lsd-steps", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--case", action="append", choices=[row[0] for row in CASES])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    selected = set(args.case or [row[0] for row in CASES])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    environment = sanitized_environment()
    environment.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
    )
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)

    for case, prompt, complexity in CASES:
        if case not in selected:
            continue
        suffix = "baseline_rerun" if args.backend == "legacy-python" else "optimized"
        if args.backend == "optimized-native" and args.lsd_steps != 2:
            suffix += f"_lsd{args.lsd_steps}"
        output = args.output_dir / f"{case}_pocket_{suffix}.mp3"
        output.unlink(missing_ok=True)
        pre_idle_seconds, idle_cpu = wait_for_idle()
        command = build_command(args, prompt, output)
        print(f"START {case}/{args.backend}: idle CPU {idle_cpu:.1f}%", flush=True)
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
        with ProcessTreeMonitor(process.pid, output, started) as monitor:
            try:
                stdout, stderr = process.communicate(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
                raise TimeoutError(f"{case} exceeded {args.timeout:.0f} seconds")
        wall = time.perf_counter() - started
        if process.returncode:
            raise RuntimeError(
                f"{case} failed ({process.returncode})\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f"{case} did not deliver {output}")
        lingering = matching_tts_processes()
        if lingering:
            raise RuntimeError(f"{case} left TTS processes running: {lingering}")
        stats = audio_stats(output)
        run = {
            "case": case,
            "complexity": complexity,
            "backend": args.backend,
            "prompt": portable_path(prompt, ROOT),
            "output": portable_path(output, ROOT),
            "pre_idle_seconds": pre_idle_seconds,
            "idle_system_cpu_percent": idle_cpu,
            "wall_seconds": wall,
            "file_bytes": output.stat().st_size,
            "cold_realtime_x": float(stats["audio_seconds"]) / wall,
            "audio": stats,
            "resources": monitor.summary(),
            "stdout": scrub_local_text(stdout, ROOT),
            "stderr": scrub_local_text(stderr, ROOT),
            "processes_after": lingering,
        }
        runs.append(run)
        print(
            f"DONE {case}: {wall:.3f}s wall / {stats['audio_seconds']:.2f}s audio "
            f"= {run['cold_realtime_x']:.2f}x, "
            f"RSS {run['resources']['process_tree_peak_rss_mb']:.0f} MB",
            flush=True,
        )

    total_wall = sum(float(run["wall_seconds"]) for run in runs)
    total_audio = sum(float(run["audio"]["audio_seconds"]) for run in runs)
    report = {
        "schema_version": 1,
        "backend": args.backend,
        "conditions": {
            "os": "Windows 11",
            "cpu": "AMD Ryzen 9 5900HS (8C/16T)",
            "gpu": "NVIDIA RTX 3050 Ti Laptop 4 GB (unused by Pocket)",
            "ram": "32 GB",
            "isolation": "fresh process per case; no resident TTS between cases",
            "seed": args.seed,
            "lsd_steps": args.lsd_steps if args.backend == "optimized-native" else None,
        },
        "runs": runs,
        "aggregate": {
            "tasks": len(runs),
            "total_wall_seconds": total_wall,
            "total_audio_seconds": total_audio,
            "cold_realtime_x": total_audio / total_wall,
            "peak_rss_mb": max(
                (float(run["resources"]["process_tree_peak_rss_mb"]) for run in runs),
                default=0.0,
            ),
            "total_file_bytes": sum(int(run["file_bytes"]) for run in runs),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
