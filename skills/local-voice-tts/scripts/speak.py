#!/usr/bin/env python3
"""Render short or long text with a local cloned voice."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

from native_chatterbox import (
    NativePaths,
    build_command as build_native_command,
    environment_for_device,
    request_wav,
    run_file as run_native_file,
    runtime_version,
    temporary_server,
)
from private_environment import sanitized_environment

SKILL_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHATTERBOX_STATE = SKILL_ROOT / "assets" / "emily_chatterbox_voice.gguf"

SUPPORTED_CHATTERBOX_TAGS = {
    "clear throat",
    "sigh",
    "shush",
    "cough",
    "groan",
    "sniff",
    "gasp",
    "chuckle",
    "laugh",
}


def split_oversized_unit(unit: str, maximum: int) -> list[str]:
    if len(unit) <= maximum:
        return [unit]
    clauses = re.split(r"(?<=[,;:])\s+", unit)
    if len(clauses) > 1:
        pieces: list[str] = []
        current = ""
        for clause in clauses:
            candidate = f"{current} {clause}".strip()
            if current and len(candidate) > maximum:
                pieces.extend(split_oversized_unit(current, maximum))
                current = clause
            else:
                current = candidate
        if current:
            pieces.extend(split_oversized_unit(current, maximum))
        return pieces

    words = unit.split()
    pieces = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if current and len(candidate) > maximum:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, maximum: int) -> list[str]:
    cleaned = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n"))
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
    if not cleaned:
        raise ValueError("No text was supplied.")
    sentence_units = [
        piece.strip()
        for piece in re.split(r"(?<=[.!?])\s+|\n+", cleaned)
        if piece.strip()
    ]
    expanded: list[str] = []
    for unit in sentence_units:
        expanded.extend(split_oversized_unit(unit, maximum))

    chunks: list[str] = []
    current = ""
    for unit in expanded:
        candidate = f"{current} {unit}".strip()
        if current and len(candidate) > maximum:
            chunks.append(current)
            current = unit
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def resolve_text(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text
    if args.text_file is not None:
        path = Path(args.text_file).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Text file does not exist: {path}")
        return path.read_text(encoding="utf-8-sig")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise ValueError("Provide --text, --text-file, or pipe UTF-8 text on stdin.")


def resolve_batch(args: argparse.Namespace) -> list[dict[str, str]]:
    path = Path(args.batch_file).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Batch file does not exist: {path}")
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        raise ValueError("Batch file is empty.")
    if raw.startswith("["):
        values = json.loads(raw)
    else:
        values = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(values, list) or not values:
        raise ValueError("Batch input must contain at least one JSON object.")
    resolved: list[dict[str, str]] = []
    names: set[str] = set()
    for index, value in enumerate(values, 1):
        if not isinstance(value, dict) or not str(value.get("text", "")).strip():
            raise ValueError(
                f"Batch item {index} must be an object with non-empty text."
            )
        name = str(value.get("name") or f"utterance_{index:03d}")
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._")
        if not safe_name:
            safe_name = f"utterance_{index:03d}"
        if safe_name.lower() in names:
            raise ValueError(f"Batch item {index} repeats output name: {safe_name}")
        names.add(safe_name.lower())
        resolved.append({"text": str(value["text"]), "name": safe_name})
    return resolved


def resolve_reference(args: argparse.Namespace) -> Path | None:
    if not args.reference:
        return None
    return Path(args.reference).expanduser().resolve()


def resolve_voice_state(args: argparse.Namespace) -> Path | None:
    if not args.voice_state:
        return DEFAULT_CHATTERBOX_STATE if args.engine == "chatterbox" else None
    return Path(args.voice_state).expanduser().resolve()


def voice_state_destination(args: argparse.Namespace, reference: Path) -> Path:
    if args.voice_state:
        return Path(args.voice_state).expanduser().resolve()
    if args.engine == "chatterbox":
        return reference.with_name(f"{reference.stem}_chatterbox_voice.gguf")
    return reference.with_name(f"{reference.stem}_pocket_voice.safetensors")


def resolved_chunk_chars(args: argparse.Namespace) -> int:
    if args.chunk_chars is not None:
        return args.chunk_chars
    return 4096 if args.engine == "chatterbox" else 300


def resolved_pause_ms(args: argparse.Namespace) -> int:
    if args.pause_ms is not None:
        return args.pause_ms
    return 220 if args.engine == "chatterbox" else 180


def bracketed_tags(text: str) -> set[str]:
    return {match.strip().lower() for match in re.findall(r"\[([^\[\]]+)\]", text)}


def report_tag_compatibility(text: str, engine: str) -> None:
    tags = bracketed_tags(text)
    if not tags:
        return
    if engine == "pocket":
        print(
            "WARNING: Pocket TTS does not support paralinguistic tags and may pronounce "
            "bracketed text. Use --engine chatterbox for expressive tags.",
            file=sys.stderr,
        )
        return
    unsupported = sorted(tags - SUPPORTED_CHATTERBOX_TAGS)
    if unsupported:
        rendered = ", ".join(f"[{tag}]" for tag in unsupported)
        print(
            f"WARNING: Unsupported Chatterbox tag(s) may be pronounced: {rendered}",
            file=sys.stderr,
        )


def load_pocket(args: argparse.Namespace):
    if args.allow_download:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
    else:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import numpy as np
    import torch
    from pocket_tts import TTSModel, export_model_state

    print("Loading Kyutai Pocket TTS on CPU.")
    load_options = {"language": "english"}
    if args.temperature is not None:
        load_options["temp"] = args.temperature
    model = TTSModel.load_model(**load_options)
    model.to("cpu").eval()
    if not model.has_voice_cloning:
        raise RuntimeError(
            "The official voice-cloning weights are not available locally. "
            "Run scripts\\setup.ps1 after authorizing kyutai/pocket-tts on Hugging Face."
        )
    return model, torch, np, export_model_state


def normalize_audio(audio, torch_module):
    rendered = audio.detach().float().cpu()
    while rendered.ndim > 2:
        rendered = rendered.squeeze(0)
    if rendered.ndim == 2:
        rendered = rendered.mean(dim=0)
    fade_frames = min(192, rendered.numel() // 2)
    if fade_frames:
        ramp = torch_module.linspace(0.0, 1.0, fade_frames)
        rendered[:fade_frames] *= ramp
        rendered[-fade_frames:] *= ramp.flip(0)
    peak = rendered.abs().max().item() if rendered.numel() else 0.0
    if peak > 0.98:
        rendered *= 0.98 / peak
    return rendered


def tensor_to_pcm16(audio, numpy_module) -> bytes:
    samples = audio.clamp(-1.0, 1.0).numpy()
    return (samples * 32767.0).astype(numpy_module.dtype("<i2"), copy=False).tobytes()


def encode_output(rendered_wav: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".wav":
        shutil.copyfile(rendered_wav, output_path)
        return
    if output_path.suffix.lower() != ".mp3":
        raise ValueError("Output must end in .wav or .mp3.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is required for MP3 output but was not found on PATH."
        )
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(rendered_wav),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(output_path),
        ],
        check=True,
        env=sanitized_environment(),
    )


def encode_chatterbox_output(rendered_wav: Path, output_path: Path) -> None:
    """Deliver lossless WAV or compact, widely compatible high-quality MP3."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".wav":
        shutil.copyfile(rendered_wav, output_path)
        return
    if output_path.suffix.lower() != ".mp3":
        raise ValueError("Chatterbox output must end in .wav or .mp3.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg is required for compact MP3 output but was not found on PATH."
        )
    # LAME V0 measured ~4.4x smaller than 24 kHz PCM on the three-case corpus,
    # while retaining better signal fidelity than the smaller 64 kbps options.
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(rendered_wav),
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
            "GENERATOR=Local Chatterbox Turbo Q8/Q4",
            "-metadata",
            (
                "AI_CONTENT_NOTICE=This audio was synthesized by an AI text-to-speech "
                "model. It is not a recording of a human speaker."
            ),
            "-metadata",
            (
                "comment=This audio was synthesized by an AI text-to-speech model. "
                "It is not a recording of a human speaker."
            ),
            str(output_path),
        ],
        check=True,
        env=sanitized_environment(),
    )


def _runtime_root() -> Path:
    configured = os.environ.get("LOCAL_VOICE_TTS_RUNTIME")
    if configured:
        return Path(configured).expanduser().resolve()
    return Path.home() / ".codex" / "runtimes" / "chatterbox-turbo"


def _baker_python() -> Path:
    executable = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    dedicated = _runtime_root() / "voice-baker" / ".venv" / executable
    if dedicated.is_file():
        return dedicated
    # Reuse a compatible legacy official runtime when one already exists. This
    # avoids duplicating several gigabytes solely for occasional voice baking.
    shared = _runtime_root() / ".venv" / executable
    if os.name == "nt":
        packages = shared.parent.parent / "Lib" / "site-packages"
        if (
            shared.is_file()
            and (packages / "chatterbox").is_dir()
            and (packages / "gguf").is_dir()
        ):
            return shared
    return dedicated


def bake_chatterbox_voice(
    reference: Path,
    destination: Path,
    *,
    device: str,
    force: bool = False,
) -> Path:
    baker = _baker_python()
    if not baker.is_file():
        raise FileNotFoundError(
            "The one-time Chatterbox voice baker is not installed. Run "
            "scripts/setup.ps1 -Engine chatterbox -InstallVoiceBaker first."
        )
    command = [
        str(baker),
        str(Path(__file__).with_name("prepare_chatterbox_voice.py")),
        "--reference",
        str(reference),
        "--output",
        str(destination),
        "--device",
        device,
        "--confirm-voice-rights",
    ]
    if force:
        command.append("--force")
    subprocess.run(command, check=True, env=sanitized_environment())
    return destination


def cached_chatterbox_voice(reference: Path, *, device: str) -> Path:
    digest = hashlib.sha256(reference.read_bytes()).hexdigest()[:16]
    destination = (
        _runtime_root()
        / "voices"
        / f"{re.sub(r'[^A-Za-z0-9._-]', '_', reference.stem)}-{digest}.chatterbox.gguf"
    )
    if not destination.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        bake_chatterbox_voice(reference, destination, device=device)
    return destination


def resolve_chatterbox_voice(args: argparse.Namespace) -> Path:
    if args.reference:
        reference = resolve_reference(args)
        if reference is None or not reference.is_file():
            raise FileNotFoundError(f"Voice reference does not exist: {reference}")
        voice_state = cached_chatterbox_voice(reference, device=args.device)
    else:
        voice_state = resolve_voice_state(args)
    if voice_state is None or not voice_state.is_file():
        raise FileNotFoundError(
            f"Chatterbox GGUF voice pack does not exist: {voice_state}"
        )
    if voice_state.suffix.lower() != ".gguf":
        raise ValueError(
            "Optimized Chatterbox --voice-state must be a .gguf voice pack. "
            "Recreate old .pt states with scripts/prepare-voice.ps1."
        )
    return voice_state


def prepare_voice(args: argparse.Namespace) -> None:
    reference = resolve_reference(args)
    if reference is None:
        raise ValueError("--prepare-voice requires --reference.")
    destination = voice_state_destination(args, reference)
    if not reference.is_file():
        raise FileNotFoundError(f"Voice reference does not exist: {reference}")
    print(f"Extracting speaker and delivery state from: {reference}")
    if args.engine == "pocket":
        model, _, _, export_model_state = load_pocket(args)
        state = model.get_state_for_audio_prompt(reference, truncate=True)
        destination.parent.mkdir(parents=True, exist_ok=True)
        export_model_state(state, destination)
    else:
        bake_chatterbox_voice(
            reference, destination, device=args.device, force=args.force
        )
    print(f"VOICE_READY: {destination}")


def output_path(args: argparse.Namespace) -> Path:
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else Path.cwd()
        / (
            f"local_voice_reply_{time.strftime('%Y%m%d_%H%M%S')}"
            f"{'.mp3' if args.engine == 'chatterbox' else '.wav'}"
        )
    )
    if output.suffix.lower() not in {".wav", ".mp3"}:
        raise ValueError("Output must end in .wav or .mp3.")
    return output


def write_audio(
    *,
    args: argparse.Namespace,
    chunks: list[str],
    sample_rate: int,
    torch_module,
    numpy_module,
    generate_segment,
    engine_label: str,
    device_label: str,
) -> Path:
    output = output_path(args)
    pause_ms = resolved_pause_ms(args)
    with tempfile.TemporaryDirectory(
        prefix=f"codex-{args.engine}-voice-"
    ) as temp_directory:
        rendered_wav = Path(temp_directory) / "rendered.wav"
        total_frames = 0
        with wave.open(str(rendered_wav), "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(sample_rate)
            pause_frames = max(0, round(sample_rate * pause_ms / 1000))
            pause_bytes = b"\x00\x00" * pause_frames

            for index, chunk in enumerate(chunks, 1):
                print(f"Generating segment {index}/{len(chunks)}: {chunk}")
                torch_module.manual_seed(args.seed + index - 1)
                try:
                    audio = generate_segment(chunk)
                except torch_module.cuda.OutOfMemoryError as exc:
                    torch_module.cuda.empty_cache()
                    raise RuntimeError(
                        "Chatterbox Turbo exhausted GPU memory. Close other GPU-heavy apps "
                        "and retry, or use --engine pocket."
                    ) from exc
                audio = normalize_audio(audio, torch_module)
                writer.writeframes(tensor_to_pcm16(audio, numpy_module))
                total_frames += audio.numel()
                if index < len(chunks) and pause_frames:
                    writer.writeframes(pause_bytes)
                    total_frames += pause_frames

        encode_output(rendered_wav, output)

    duration = total_frames / sample_rate
    print(
        f"SUCCESS: {output}\nDuration: {duration:.2f}s | Segments: {len(chunks)} "
        f"| Engine: {engine_label} | Device: {device_label}"
    )
    return output


def render_pocket(args: argparse.Namespace, text: str) -> Path | None:
    voice_state = resolve_voice_state(args)
    model, torch, np, _ = load_pocket(args)
    if args.check:
        if voice_state:
            if not voice_state.is_file():
                raise FileNotFoundError(
                    f"Pocket voice state does not exist: {voice_state}"
                )
            model.get_state_for_audio_prompt(voice_state)
            print(f"READY: Pocket TTS and voice state loaded from {voice_state}.")
        else:
            print("READY: Pocket TTS model loaded.")
        return None

    if voice_state:
        if not voice_state.is_file():
            raise FileNotFoundError(f"Pocket voice state does not exist: {voice_state}")
        state = model.get_state_for_audio_prompt(voice_state)
    else:
        reference = resolve_reference(args)
        if reference is None or not reference.is_file():
            raise FileNotFoundError(
                "Provide an existing --voice-state or an authorized --reference."
            )
        state = model.get_state_for_audio_prompt(reference, truncate=True)

    chunks = chunk_text(text, resolved_chunk_chars(args))
    return write_audio(
        args=args,
        chunks=chunks,
        sample_rate=model.sample_rate,
        torch_module=torch,
        numpy_module=np,
        generate_segment=lambda chunk: model.generate_audio(
            state, chunk, copy_state=True
        ),
        engine_label="Pocket TTS",
        device_label="CPU",
    )


def render_chatterbox(args: argparse.Namespace, text: str) -> Path | None:
    voice_state = resolve_chatterbox_voice(args)

    paths = NativePaths.resolve(args.quant)
    paths.validate()
    if args.check:
        version = runtime_version(paths)
        print(
            f"READY: native Chatterbox Turbo {args.quant.upper()} and voice pack "
            f"{voice_state} are available offline.\n{version}"
        )
        return None

    if args.stream:
        command = build_native_command(
            paths=paths,
            voice_pack=voice_state,
            text=text,
            seed=args.seed,
            stream=True,
        )
        completed = subprocess.run(
            command,
            env=environment_for_device(args.device),
            stdout=sys.stdout.buffer,
        )
        if completed.returncode:
            raise RuntimeError(
                f"Native Chatterbox streaming failed ({completed.returncode})."
            )
        return None

    output = output_path(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(
        prefix="local-voice-chatterbox-native-"
    ) as temporary:
        rendered_wav = Path(temporary) / "rendered.wav"
        completed, used_decoder_cpu = run_native_file(
            paths=paths,
            voice_pack=voice_state,
            text=text,
            seed=args.seed,
            output=rendered_wav,
            device=args.device,
        )
        if used_decoder_cpu:
            print(
                "GPU OOM: retried this task with the decoder on CPU.", file=sys.stderr
            )
        if completed.returncode:
            raise RuntimeError(
                completed.stderr.strip() or "Native Chatterbox generation failed."
            )
        if not rendered_wav.is_file() or rendered_wav.stat().st_size == 0:
            raise RuntimeError("Native Chatterbox exited without producing audio.")
        with wave.open(str(rendered_wav), "rb") as reader:
            duration = reader.getnframes() / reader.getframerate()
        encode_chatterbox_output(rendered_wav, output)

    elapsed = time.perf_counter() - started
    print(
        f"SUCCESS: {output}\nDuration: {duration:.2f}s | End-to-end: {elapsed:.2f}s "
        f"| Engine: Chatterbox Turbo {args.quant.upper()} native | Device: {args.device}"
    )
    return output


def render_chatterbox_batch(args: argparse.Namespace) -> list[Path]:
    """Render several utterances with one temporary resident model."""

    items = resolve_batch(args)
    voice_state = resolve_chatterbox_voice(args)
    paths = NativePaths.resolve(args.quant)
    paths.validate()
    output_directory = (
        Path(args.batch_output_dir).expanduser().resolve()
        if args.batch_output_dir
        else Path.cwd() / f"local_voice_batch_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    extension = args.batch_format
    delivered: list[Path] = []
    with tempfile.TemporaryDirectory(
        prefix="local-voice-chatterbox-batch-"
    ) as temporary:
        temporary_path = Path(temporary)
        with temporary_server(
            paths=paths, voice_pack=voice_state, device=args.device
        ) as url:
            for index, item in enumerate(items, 1):
                report_tag_compatibility(item["text"], "chatterbox")
                print(f"Generating batch item {index}/{len(items)}: {item['name']}")
                wav = temporary_path / f"{index:03d}.wav"
                wav.write_bytes(
                    request_wav(url, text=item["text"], seed=args.seed + index - 1)
                )
                destination = output_directory / f"{item['name']}.{extension}"
                encode_chatterbox_output(wav, destination)
                delivered.append(destination)
    for destination in delivered:
        print(f"SUCCESS: {destination}")
    print(f"Batch complete: {len(delivered)} files; model stopped.")
    return delivered


def render(args: argparse.Namespace) -> Path | None:
    if args.list_tags:
        print("\n".join(f"[{tag}]" for tag in sorted(SUPPORTED_CHATTERBOX_TAGS)))
        return None
    if args.prepare_voice:
        prepare_voice(args)
        return None

    if args.batch_file:
        if args.engine != "chatterbox":
            raise ValueError("--batch-file currently requires --engine chatterbox.")
        render_chatterbox_batch(args)
        return None

    if args.check:
        text = ""
    else:
        text = resolve_text(args)
        report_tag_compatibility(text, args.engine)

    if args.dry_run:
        chunks = chunk_text(text, resolved_chunk_chars(args))
        for index, chunk in enumerate(chunks, 1):
            print(f"[{index}/{len(chunks)}] {chunk}")
        return None

    if args.engine == "chatterbox":
        return render_chatterbox(args, text)
    return render_pocket(args, text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Create a short or long local cloned-voice WAV/MP3. "
            "Native Chatterbox Turbo Q8 is the default; Pocket TTS is the CPU option."
        )
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Text to speak.")
    source.add_argument("--text-file", help="UTF-8 text file to speak.")
    source.add_argument(
        "--batch-file",
        help="Chatterbox JSON/JSONL batch; keeps one model loaded for all items.",
    )
    parser.add_argument("-o", "--output", help="Destination .wav or .mp3 path.")
    parser.add_argument("--batch-output-dir", default=None)
    parser.add_argument("--batch-format", choices=("mp3", "wav"), default="mp3")
    parser.add_argument(
        "--engine",
        choices=("pocket", "chatterbox"),
        default="chatterbox",
        help="Synthesis engine. Default: chatterbox.",
    )
    parser.add_argument("--reference", default=None, help="Source voice audio.")
    parser.add_argument(
        "--voice-state", default=None, help="Cached engine-specific voice state."
    )
    parser.add_argument("--chunk-chars", type=int, default=None)
    parser.add_argument("--pause-ms", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--quant",
        choices=("q8", "q4"),
        default="q8",
        help="Native Chatterbox weights. Q8 is the quality/speed default; Q4 saves VRAM.",
    )
    parser.add_argument("--seed", type=int, default=593)
    parser.add_argument("--prepare-voice", action="store_true")
    parser.add_argument(
        "--force", action="store_true", help="Replace a prepared voice output."
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Chatterbox only: write raw 24 kHz mono s16le PCM to stdout.",
    )
    parser.add_argument(
        "--confirm-voice-rights",
        action="store_true",
        help="Confirm lawful permission to clone the supplied reference voice.",
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-tags", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.chunk_chars is not None and args.chunk_chars < 80:
        raise ValueError("--chunk-chars must be at least 80.")
    if args.pause_ms is not None and not 0 <= args.pause_ms <= 5000:
        raise ValueError("--pause-ms must be between 0 and 5000.")
    if args.temperature is not None and not 0.05 <= args.temperature <= 2.0:
        raise ValueError("--temperature must be between 0.05 and 2.0.")
    if not 0.0 < args.top_p <= 1.0:
        raise ValueError("--top-p must be greater than 0 and at most 1.")
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")
    if args.repetition_penalty <= 0:
        raise ValueError("--repetition-penalty must be greater than 0.")
    if args.prepare_voice and not args.reference:
        raise ValueError("--prepare-voice requires --reference.")
    if args.reference and not args.confirm_voice_rights:
        raise ValueError(
            "Using a voice reference requires --confirm-voice-rights. "
            "Only clone voices with explicit lawful permission."
        )
    if args.reference and args.voice_state:
        raise ValueError("Use either --reference or --voice-state, not both.")
    if args.engine == "chatterbox" and (
        args.chunk_chars is not None or args.pause_ms is not None
    ):
        raise ValueError(
            "Native Chatterbox manages its own sentence/chunk continuity; "
            "--chunk-chars and --pause-ms are Pocket-only controls."
        )
    if args.engine == "chatterbox" and (
        args.temperature is not None
        or args.top_p != 0.95
        or args.top_k != 1000
        or args.repetition_penalty != 1.2
    ):
        raise ValueError(
            "The native Chatterbox backend exposes seed and quantization, not the "
            "official PyTorch sampler controls."
        )
    if (
        not args.prepare_voice
        and not args.check
        and not args.list_tags
        and not args.dry_run
        and args.engine == "pocket"
        and not args.voice_state
        and not args.reference
    ):
        raise ValueError("Provide --voice-state or an authorized --reference.")
    if args.stream and args.engine != "chatterbox":
        raise ValueError("--stream is available only with --engine chatterbox.")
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
        and args.text is None
        and args.text_file is None
        and args.batch_file is None
        and sys.stdin.isatty()
    ):
        raise ValueError("Provide --text, --text-file, or piped UTF-8 text.")


def generate(
    text: str,
    voice: str | Path | None = None,
    reference_audio: str | Path | None = None,
    *,
    output: str | Path | None = None,
    engine: str = "chatterbox",
    confirm_voice_rights: bool = False,
    seed: int = 593,
    quant: str = "q8",
    device: str = "auto",
) -> Path:
    """Simple programmatic API; the model process exits after each complete task."""

    arguments = [
        "--engine",
        engine,
        "--text",
        text,
        "--seed",
        str(seed),
        "--quant",
        quant,
        "--device",
        device,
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
    rendered = render(args)
    if rendered is None:
        raise RuntimeError("Generation completed without a delivered audio file.")
    return rendered


def main() -> int:
    try:
        args = build_parser().parse_args()
        validate_args(args)
        render(args)
        return 0
    except (
        AssertionError,
        FileNotFoundError,
        ModuleNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
