#!/usr/bin/env python3
"""Native ONNX INT8 Pocket TTS controller with cloning, batch, and streaming."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from array import array
from pathlib import Path
from typing import BinaryIO

from private_environment import sanitized_environment

SKILL_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = Path.home() / ".codex" / "runtimes" / "pocket-tts-native"
MODELS_DIR = RUNTIME_ROOT / "models"
VOICES_DIR = RUNTIME_ROOT / "voices"
EXECUTABLE = RUNTIME_ROOT / ("pocket-tts.exe" if os.name == "nt" else "pocket-tts")
DEFAULT_REFERENCE = SKILL_ROOT / "assets" / "emily_pocket_reference.mp3"
REQUIRED_MODELS = (
    "mimi_encoder.onnx",
    "text_conditioner.onnx",
    "flow_lm_main_int8.onnx",
    "flow_lm_flow_int8.onnx",
    "mimi_decoder_int8.onnx",
    "tokenizer.model",
)
PROFILE_SCHEMA = "local-voice-pocket-profile-v1"
TAG_PATTERN = re.compile(r"\[[^\]\r\n]{1,80}\]")


def require_runtime() -> None:
    required = [
        EXECUTABLE,
        RUNTIME_ROOT / ("onnxruntime.dll" if os.name == "nt" else "libonnxruntime.so"),
        *(MODELS_DIR / name for name in REQUIRED_MODELS),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Optimized Pocket runtime is incomplete:\n  - "
            + "\n  - ".join(missing)
            + "\nRun scripts\\setup.ps1 -Engine pocket."
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def voice_cache_name(reference: Path) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", reference.stem).strip("._") or "voice"
    suffix = reference.suffix.casefold()
    if suffix not in {".wav", ".mp3", ".flac", ".ogg"}:
        raise ValueError("Pocket reference audio must be WAV, MP3, FLAC, or OGG.")
    return f"{safe}-{sha256_file(reference)[:16]}{suffix}"


def cache_reference(reference: Path) -> str:
    reference = reference.expanduser().resolve()
    if not reference.is_file():
        raise FileNotFoundError(f"Voice reference does not exist: {reference}")
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    name = voice_cache_name(reference)
    destination = VOICES_DIR / name
    if not destination.is_file():
        temporary = destination.with_name(f".{destination.name}.{os.getpid()}.partial")
        try:
            shutil.copyfile(reference, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return name


def load_profile(path: Path) -> str:
    profile_path = path.expanduser().resolve()
    if profile_path.suffix.casefold() == ".safetensors":
        raise ValueError(
            "Legacy Pocket .safetensors states are not used by the optimized native "
            "engine. Recreate the voice as a compact .pocket.json profile."
        )
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid Pocket voice profile: {profile_path}") from exc
    if profile.get("schema") != PROFILE_SCHEMA or not profile.get("voice"):
        raise ValueError(f"Unsupported Pocket voice profile: {profile_path}")
    voice = str(profile["voice"])
    if Path(voice).name != voice or not (VOICES_DIR / voice).is_file():
        raise FileNotFoundError(
            f"Cached reference for {profile_path} is missing. Prepare the voice again."
        )
    return voice


def resolve_voice(args: argparse.Namespace) -> str:
    if args.voice_state:
        return load_profile(args.voice_state)
    return cache_reference((args.reference or DEFAULT_REFERENCE).expanduser().resolve())


def profile_destination(args: argparse.Namespace, reference: Path) -> Path:
    if args.voice_state:
        destination = args.voice_state.expanduser().resolve()
    else:
        destination = reference.with_name(f"{reference.stem}.pocket.json")
    if destination.suffix.casefold() != ".json":
        raise ValueError("Prepared native Pocket voice profiles must end in .json.")
    return destination


def read_text(args: argparse.Namespace) -> str:
    if args.text is not None:
        value = args.text
    elif args.text_file is not None:
        path = args.text_file.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Text file does not exist: {path}")
        value = path.read_text(encoding="utf-8-sig")
    elif not sys.stdin.isatty():
        value = sys.stdin.buffer.read().decode("utf-8-sig")
    else:
        raise ValueError("Provide --text, --text-file, or piped UTF-8 text.")
    value = value.strip()
    if not value:
        raise ValueError("Text is empty.")
    if TAG_PATTERN.search(value):
        print(
            "WARNING: Pocket may speak bracketed tags literally. Use natural wording "
            "and punctuation, or Chatterbox for supported reaction tags.",
            file=sys.stderr,
        )
    return value


def resolve_batch(path: Path) -> list[dict[str, str]]:
    batch_path = path.expanduser().resolve()
    if not batch_path.is_file():
        raise FileNotFoundError(f"Batch file does not exist: {batch_path}")
    raw = batch_path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        raise ValueError("Batch file is empty.")
    values = (
        json.loads(raw)
        if raw.startswith("[")
        else [json.loads(line) for line in raw.splitlines() if line.strip()]
    )
    if not isinstance(values, list) or not values:
        raise ValueError("Batch input must contain at least one JSON object.")
    result: list[dict[str, str]] = []
    names: set[str] = set()
    for index, value in enumerate(values, start=1):
        if not isinstance(value, dict) or not str(value.get("text", "")).strip():
            raise ValueError(f"Batch item {index} requires non-empty text.")
        name = str(value.get("name") or f"utterance_{index:03d}")
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._")
        safe = safe or f"utterance_{index:03d}"
        if safe.casefold() in names:
            raise ValueError(f"Batch item {index} repeats output name: {safe}")
        names.add(safe.casefold())
        result.append({"name": safe, "text": str(value["text"]).strip()})
    return result


def native_base(
    *, threads: int, seed: int, temperature: float, lsd_steps: int = 2
) -> list[str]:
    return [
        str(EXECUTABLE),
        "--precision",
        "int8",
        "--threads",
        str(threads),
        "--seed",
        str(seed),
        "--temperature",
        str(temperature),
        "--lsd-steps",
        str(lsd_steps),
        "--models-dir",
        str(MODELS_DIR),
        "--tokenizer",
        str(MODELS_DIR / "tokenizer.model"),
        "--voices-dir",
        str(VOICES_DIR),
    ]


def native_command(
    *,
    text: str,
    voice: str,
    rendered_wav: Path,
    threads: int,
    seed: int,
    temperature: float,
    lsd_steps: int = 2,
) -> list[str]:
    return [
        *native_base(
            threads=threads,
            seed=seed,
            temperature=temperature,
            lsd_steps=lsd_steps,
        ),
        text,
        voice,
        str(rendered_wav),
    ]


def resolve_output(args: argparse.Namespace) -> Path:
    output = (
        args.output.expanduser().resolve()
        if args.output
        else (
            Path.cwd() / f"local_voice_{time.strftime('%Y%m%d_%H%M%S')}.mp3"
        ).resolve()
    )
    if output.suffix.casefold() not in {".wav", ".mp3"}:
        raise ValueError("Output must end in .wav or .mp3.")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def encode_mp3(source: Path, destination: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for compact MP3 delivery.")
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            "0",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-id3v2_version",
            "3",
            "-metadata",
            "AI_GENERATED=true",
            "-metadata",
            "GENERATOR=PocketTTS.cpp ONNX INT8",
            "-metadata",
            "comment=AI-generated voice imitation; not a human recording.",
            str(destination),
        ],
        check=True,
        env=sanitized_environment(),
    )


def deliver_wav(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="pocket-delivery-", dir=destination.parent
    ) as temp:
        staged = Path(temp) / f"delivered{destination.suffix.casefold()}"
        if destination.suffix.casefold() == ".mp3":
            encode_mp3(source, staged)
        else:
            shutil.copyfile(source, staged)
        os.replace(staged, destination)


def generate_file(
    text: str,
    voice: str,
    output: Path,
    *,
    threads: int,
    seed: int,
    temperature: float,
    lsd_steps: int = 2,
) -> Path:
    require_runtime()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pocket-render-") as temp:
        rendered = Path(temp) / "rendered.wav"
        completed = subprocess.run(
            native_command(
                text=text,
                voice=voice,
                rendered_wav=rendered,
                threads=threads,
                seed=seed,
                temperature=temperature,
                lsd_steps=lsd_steps,
            ),
            env=sanitized_environment(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode:
            raise RuntimeError(
                completed.stderr.strip() or "Native Pocket generation failed."
            )
        if not rendered.is_file() or rendered.stat().st_size <= 44:
            raise RuntimeError("Native Pocket exited without audio.")
        deliver_wav(rendered, output)
    duration_match = re.search(r"([0-9.]+)s audio in", completed.stderr)
    metrics = {
        "engine": "PocketTTS.cpp ONNX INT8",
        "threads": threads,
        "lsd_steps": lsd_steps,
        "seed": seed,
        "audio_seconds": float(duration_match.group(1)) if duration_match else None,
        "full_delivery_seconds": time.perf_counter() - started,
        "file_bytes": output.stat().st_size,
        "output": str(output),
    }
    print("POCKET_NATIVE_METRICS_JSON:" + json.dumps(metrics, sort_keys=True))
    print(f"SUCCESS: {output}")
    return output


def choose_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def wait_for_server(
    port: int, process: subprocess.Popen[bytes], timeout: float = 30.0
) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Temporary Pocket batch server exited during startup.")
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.1)
    raise TimeoutError("Temporary Pocket batch server did not become ready.")


def request_server_wav(port: int, *, text: str, voice: str) -> bytes:
    body = json.dumps(
        {"model": "pocket-tts", "input": text, "voice": voice, "response_format": "wav"}
    ).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/speech",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        audio = response.read()
    if len(audio) <= 44 or audio[:4] != b"RIFF":
        raise RuntimeError("Temporary Pocket server returned invalid WAV audio.")
    return audio


def render_batch(args: argparse.Namespace, voice: str) -> list[Path]:
    require_runtime()
    items = resolve_batch(args.batch_file)
    destination = (
        args.batch_output_dir.expanduser().resolve()
        if args.batch_output_dir
        else (Path.cwd() / f"pocket_batch_{time.strftime('%Y%m%d_%H%M%S')}").resolve()
    )
    destination.mkdir(parents=True, exist_ok=True)
    port = choose_loopback_port()
    command = [
        *native_base(
            threads=args.threads,
            seed=args.seed,
            temperature=args.temperature or 0.7,
            lsd_steps=args.lsd_steps,
        ),
        "--server",
        "--port",
        str(port),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    outputs: list[Path] = []
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=log,
            env=sanitized_environment(),
            creationflags=creationflags,
        )
        try:
            wait_for_server(port, process)
            for item in items:
                output = destination / f"{item['name']}.{args.batch_format}"
                with tempfile.TemporaryDirectory(prefix="pocket-batch-item-") as temp:
                    wav = Path(temp) / "server.wav"
                    wav.write_bytes(
                        request_server_wav(port, text=item["text"], voice=voice)
                    )
                    deliver_wav(wav, output)
                outputs.append(output)
                print(f"SUCCESS: {output}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
    return outputs


def float32_to_s16le(source: BinaryIO, destination: BinaryIO) -> None:
    carry = b""
    # BufferedReader.read(n) may wait for all n bytes on a pipe. read1() returns
    # the first available native decoder chunk, preserving low TTFA.
    read_available = getattr(source, "read1", source.read)
    while block := read_available(8 * 1024):
        data = carry + block
        complete = len(data) - len(data) % 4
        carry = data[complete:]
        floats = array("f")
        floats.frombytes(data[:complete])
        if sys.byteorder != "little":
            floats.byteswap()
        pcm = array(
            "h", (round(max(-1.0, min(1.0, value)) * 32767) for value in floats)
        )
        if sys.byteorder != "little":
            pcm.byteswap()
        destination.write(pcm.tobytes())
        destination.flush()
    if carry:
        raise RuntimeError("Native Pocket stream ended on a partial float sample.")


def stream_pcm(args: argparse.Namespace, text: str, voice: str) -> None:
    require_runtime()
    command = [
        *native_base(
            threads=args.threads,
            seed=args.seed,
            temperature=args.temperature or 0.7,
            lsd_steps=args.lsd_steps,
        ),
        "--stdout",
        text,
        voice,
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        env=sanitized_environment(),
    )
    assert process.stdout is not None
    try:
        float32_to_s16le(process.stdout, sys.stdout.buffer)
    finally:
        process.stdout.close()
    if process.wait() != 0:
        raise RuntimeError("Native Pocket streaming failed.")


def prepare_voice(args: argparse.Namespace) -> Path:
    reference = args.reference.expanduser().resolve()
    voice = cache_reference(reference)
    destination = profile_destination(args, reference)
    if destination.exists() and not args.force:
        raise FileExistsError(
            f"Voice profile already exists: {destination}; use --force."
        )
    with tempfile.TemporaryDirectory(prefix="pocket-prepare-") as temp:
        generate_file(
            "Pocket voice cache ready.",
            voice,
            Path(temp) / "ready.wav",
            threads=args.threads,
            seed=args.seed,
            temperature=args.temperature or 0.7,
            lsd_steps=args.lsd_steps,
        )
    profile = {
        "schema": PROFILE_SCHEMA,
        "engine": "PocketTTS.cpp ONNX INT8",
        "voice": voice,
        "reference_sha256": sha256_file(reference),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=destination.parent, delete=False, suffix=".partial"
    ) as staged:
        json.dump(profile, staged, indent=2)
        staged.write("\n")
        staged_path = Path(staged.name)
    try:
        os.replace(staged_path, destination)
    finally:
        staged_path.unlink(missing_ok=True)
    print(f"POCKET_VOICE_READY: {destination}")
    return destination


def check_runtime() -> None:
    require_runtime()
    if not DEFAULT_REFERENCE.is_file():
        raise FileNotFoundError(
            f"Bundled CC0 Emily reference is missing: {DEFAULT_REFERENCE}"
        )
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is required for compact MP3 delivery.")
    completed = subprocess.run(
        [str(EXECUTABLE), "--help"],
        env=sanitized_environment(),
        capture_output=True,
        text=True,
        errors="replace",
    )
    if completed.returncode:
        raise RuntimeError("The optimized Pocket executable failed its self-check.")
    print("READY: PocketTTS.cpp ONNX INT8 (8 CPU threads, 2 flow steps).")


def generate(
    text: str,
    voice: str | Path | None = None,
    reference_audio: str | Path | None = None,
    *,
    output: str | Path | None = None,
    confirm_voice_rights: bool = False,
    seed: int = 593,
    threads: int = 8,
    temperature: float = 0.7,
    lsd_steps: int = 2,
) -> Path:
    """Generate one complete file and release the native model process."""
    arguments = [
        "--text",
        text,
        "--seed",
        str(seed),
        "--threads",
        str(threads),
        "--lsd-steps",
        str(lsd_steps),
    ]
    if voice is not None:
        arguments.extend(("--voice-state", str(voice)))
    if reference_audio is not None:
        arguments.extend(("--reference", str(reference_audio)))
    if confirm_voice_rights:
        arguments.append("--confirm-voice-rights")
    if output is not None:
        arguments.extend(("--output", str(output)))
    args = build_parser().parse_args(arguments)
    validate_args(args)
    return generate_file(
        read_text(args),
        resolve_voice(args),
        resolve_output(args),
        threads=args.threads,
        seed=args.seed,
        temperature=args.temperature or 0.7,
        lsd_steps=args.lsd_steps,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text")
    source.add_argument("--text-file", type=Path)
    source.add_argument("--batch-file", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--batch-output-dir", type=Path)
    parser.add_argument("--batch-format", choices=("mp3", "wav"), default="mp3")
    parser.add_argument("--engine", choices=("pocket",), default="pocket")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--voice-state", type=Path)
    parser.add_argument("--chunk-chars", type=int)
    parser.add_argument("--pause-ms", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--quant", choices=("q8", "q4"), default="q8")
    parser.add_argument("--threads", type=int, choices=range(2, 17), default=8)
    parser.add_argument("--lsd-steps", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--seed", type=int, default=593)
    parser.add_argument("--prepare-voice", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--confirm-voice-rights", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-tags", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.reference and not args.confirm_voice_rights:
        raise ValueError(
            "Using a voice reference requires explicit lawful permission via "
            "--confirm-voice-rights."
        )
    if args.reference and args.voice_state and not args.prepare_voice:
        raise ValueError("Use either --reference or --voice-state, not both.")
    if args.prepare_voice and not args.reference:
        raise ValueError("--prepare-voice requires --reference.")
    if args.device == "cuda":
        raise ValueError("Optimized Pocket TTS is CPU-only; use --device cpu or auto.")
    if args.quant != "q8":
        raise ValueError(
            "Optimized Pocket currently supports the validated INT8/Q8 path only."
        )
    if args.chunk_chars is not None or args.pause_ms is not None:
        raise ValueError(
            "Native Pocket manages sentence chunks and continuity internally."
        )
    if args.temperature is not None and not 0.05 <= args.temperature <= 2.0:
        raise ValueError("--temperature must be between 0.05 and 2.0.")
    if args.top_p != 0.95 or args.top_k != 1000 or args.repetition_penalty != 1.2:
        raise ValueError(
            "The native Pocket backend does not expose those sampler controls."
        )
    if args.stream and args.output:
        raise ValueError(
            "--stream writes raw PCM to stdout; do not also pass --output."
        )
    if args.stream and args.batch_file:
        raise ValueError("Use either --stream or --batch-file, not both.")
    if args.batch_file and args.output:
        raise ValueError("Use --batch-output-dir instead of --output for a batch.")
    if (
        not args.prepare_voice
        and not args.check
        and not args.list_tags
        and not args.dry_run
        and args.text is None
        and args.text_file is None
        and args.batch_file is None
        and sys.stdin.isatty()
    ):
        raise ValueError(
            "Provide --text, --text-file, --batch-file, or piped UTF-8 text."
        )


def main() -> int:
    try:
        args = build_parser().parse_args()
        validate_args(args)
        if args.list_tags:
            print("Pocket has no reaction-tag syntax; use wording and punctuation.")
            return 0
        if args.check:
            check_runtime()
            return 0
        if args.prepare_voice:
            prepare_voice(args)
            return 0
        voice = resolve_voice(args)
        if args.batch_file:
            render_batch(args, voice)
            return 0
        text = read_text(args)
        if args.dry_run:
            print(
                "DRY RUN: "
                + subprocess.list2cmdline(
                    native_command(
                        text=text,
                        voice=voice,
                        rendered_wav=Path("output.wav"),
                        threads=args.threads,
                        seed=args.seed,
                        temperature=args.temperature or 0.7,
                        lsd_steps=args.lsd_steps,
                    )
                )
            )
            return 0
        if args.stream:
            stream_pcm(args, text, voice)
            return 0
        generate_file(
            text,
            voice,
            resolve_output(args),
            threads=args.threads,
            seed=args.seed,
            temperature=args.temperature or 0.7,
            lsd_steps=args.lsd_steps,
        )
        return 0
    except (
        FileExistsError,
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
        urllib.error.URLError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
