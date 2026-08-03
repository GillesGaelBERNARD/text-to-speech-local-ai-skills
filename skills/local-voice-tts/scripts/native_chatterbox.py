#!/usr/bin/env python3
"""Native Chatterbox Turbo process orchestration.

This module intentionally depends only on the Python standard library.  The
350M parameter model runs in the pinned CrispASR executable; Python is only a
small, inspectable controller that resolves assets and applies safe fallbacks.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from private_environment import sanitized_environment


CRISPASR_VERSION = "0.8.25"
MODEL_NAMES = {
    "q8": (
        "chatterbox-turbo-t3-q8_0.gguf",
        "chatterbox-turbo-s3gen-q8_0.gguf",
    ),
    "q4": (
        "chatterbox-turbo-t3-q4_k.gguf",
        "chatterbox-turbo-s3gen-q4_k.gguf",
    ),
}


def _runtime_root() -> Path:
    configured = os.environ.get("LOCAL_VOICE_TTS_RUNTIME")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path.home() / ".codex" / "runtimes" / "chatterbox-turbo"


@dataclass(frozen=True, slots=True)
class NativePaths:
    executable: Path
    t3_model: Path
    codec_model: Path

    @classmethod
    def resolve(cls, quant: str = "q8") -> "NativePaths":
        if quant not in MODEL_NAMES:
            raise ValueError(f"Unsupported Chatterbox quantization: {quant}")
        override = os.environ.get("LOCAL_VOICE_TTS_CRISPASR")
        executable = (
            Path(override).expanduser().resolve()
            if override
            else _runtime_root()
            / "crispasr"
            / ("crispasr.exe" if os.name == "nt" else "crispasr")
        )
        cache_override = os.environ.get("CRISPASR_CACHE_DIR")
        cache = (
            Path(cache_override).expanduser().resolve()
            if cache_override
            else Path.home() / ".cache" / "crispasr"
        )
        t3_name, codec_name = MODEL_NAMES[quant]
        return cls(executable, cache / t3_name, cache / codec_name)

    def validate(self) -> None:
        missing = [
            path
            for path in (self.executable, self.t3_model, self.codec_model)
            if not path.is_file()
        ]
        if missing:
            rendered = "\n".join(f"  - {path}" for path in missing)
            raise FileNotFoundError(
                "Native Chatterbox runtime assets are missing:\n"
                f"{rendered}\nRun scripts/setup.ps1 -Engine chatterbox once."
            )


def build_command(
    *,
    paths: NativePaths,
    voice_pack: Path,
    text: str,
    seed: int,
    output: Path | None = None,
    stream: bool = False,
) -> list[str]:
    """Build one complete native synthesis command.

    One command means one model load for the whole task. CrispASR manages
    sentence/chunk continuity internally instead of cold-starting each chunk.
    """

    if stream == (output is not None):
        raise ValueError("Choose exactly one of output or stream.")
    command = [
        str(paths.executable),
        "--backend",
        "chatterbox-turbo",
        "-m",
        str(paths.t3_model),
        "--codec-model",
        str(paths.codec_model),
        "--voice",
        str(voice_pack),
        "--i-have-rights",
        "--no-spoken-disclaimer",
        "--accept-marking-responsibility",
        "--seed",
        str(seed),
        "--tts",
        text,
    ]
    if stream:
        command.append("--tts-stream")
    else:
        command.extend(("--tts-output", str(output)))
    return command


def is_gpu_oom(stderr: str) -> bool:
    return bool(
        re.search(
            r"out of memory|cuda.*alloc|failed to allocate|ggml_cuda.*alloc",
            stderr,
            re.IGNORECASE,
        )
    )


def environment_for_device(device: str, *, decoder_cpu: bool = False) -> dict[str, str]:
    environment = sanitized_environment()
    if device == "cpu":
        environment["CRISPASR_CHATTERBOX_FULL_CPU"] = "1"
    elif decoder_cpu:
        environment["CRISPASR_CHATTERBOX_S3GEN_CPU"] = "1"
    return environment


def run_file(
    *,
    paths: NativePaths,
    voice_pack: Path,
    text: str,
    seed: int,
    output: Path,
    device: str,
) -> tuple[subprocess.CompletedProcess[str], bool]:
    """Render a file, retrying once with the decoder on CPU after GPU OOM."""

    command = build_command(
        paths=paths,
        voice_pack=voice_pack,
        text=text,
        seed=seed,
        output=output,
    )
    completed = subprocess.run(
        command,
        env=environment_for_device(device),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    used_decoder_cpu = False
    if completed.returncode and device != "cpu" and is_gpu_oom(completed.stderr):
        used_decoder_cpu = True
        completed = subprocess.run(
            command,
            env=environment_for_device(device, decoder_cpu=True),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    return completed, used_decoder_cpu


def runtime_version(paths: NativePaths) -> str:
    completed = subprocess.run(
        [str(paths.executable), "--version"],
        env=sanitized_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode:
        raise RuntimeError(
            completed.stderr.strip() or "CrispASR runtime validation failed."
        )
    version = completed.stdout.strip()
    if CRISPASR_VERSION not in version:
        raise RuntimeError(
            f"CrispASR {CRISPASR_VERSION} is required; found:\n{version or 'unknown version'}"
        )
    return version


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


@contextmanager
def temporary_server(
    *,
    paths: NativePaths,
    voice_pack: Path,
    device: str,
    startup_timeout: float = 120.0,
):
    """Keep one model loaded for a finite batch, then always stop it."""

    port = _free_local_port()
    command = [
        str(paths.executable),
        "--server",
        "--backend",
        "chatterbox-turbo",
        "-m",
        str(paths.t3_model),
        "--codec-model",
        str(paths.codec_model),
        "--voice",
        str(voice_pack),
        "--i-have-rights",
        "--no-spoken-disclaimer",
        "--accept-marking-responsibility",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            env=environment_for_device(device),
            stdout=log,
            stderr=log,
            text=True,
        )
        try:
            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(
                        log.read().strip() or "Chatterbox batch server exited."
                    )
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError(
                    "Chatterbox batch server did not become ready in time."
                )
            yield f"http://127.0.0.1:{port}/v1/audio/speech"
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def request_wav(url: str, *, text: str, seed: int, timeout: float = 300.0) -> bytes:
    body = json.dumps(
        {
            "input": text,
            "seed": seed,
            "response_format": "wav",
            "consent_attestation": "User confirmed lawful voice-cloning rights.",
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        rendered = response.read()
    if not rendered.startswith(b"RIFF"):
        raise RuntimeError("Chatterbox batch server returned a non-WAV response.")
    return rendered
