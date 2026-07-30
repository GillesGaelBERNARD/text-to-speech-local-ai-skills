#!/usr/bin/env python3
"""Render short or long text with a local cloned voice."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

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


def resolve_reference(args: argparse.Namespace) -> Path | None:
    if not args.reference:
        return None
    return Path(args.reference).expanduser().resolve()


def resolve_voice_state(args: argparse.Namespace) -> Path | None:
    if not args.voice_state:
        return None
    return Path(args.voice_state).expanduser().resolve()


def voice_state_destination(args: argparse.Namespace, reference: Path) -> Path:
    requested = resolve_voice_state(args)
    if requested:
        return requested
    if args.engine == "chatterbox":
        return reference.with_name(f"{reference.stem}_chatterbox_voice.pt")
    return reference.with_name(f"{reference.stem}_pocket_voice.safetensors")


def resolved_chunk_chars(args: argparse.Namespace) -> int:
    if args.chunk_chars is not None:
        return args.chunk_chars
    return 220 if args.engine == "chatterbox" else 300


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


def load_chatterbox(args: argparse.Namespace):
    if args.allow_download:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
    else:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import numpy as np
    import torch
    from chatterbox.tts_turbo import ChatterboxTurboTTS, Conditionals

    requested = args.device
    if requested == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Chatterbox Turbo requested CUDA, but CUDA is unavailable in its runtime. "
            "Run scripts\\setup.ps1 -Engine chatterbox."
        )
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = "CPU (slow fallback)"
    print(f"Loading Resemble AI Chatterbox Turbo on {device_name}.")
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    return model, torch, np, Conditionals, device, device_name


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
        raise RuntimeError("FFmpeg is required for MP3 output but was not found on PATH.")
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
    )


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
        model, torch, _, _, device, _ = load_chatterbox(args)
        model.prepare_conditionals(str(reference))
        if model.conds is None:
            raise RuntimeError("Chatterbox Turbo did not create a conditioning state.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        model.conds.save(destination)
        if device == "cuda":
            torch.cuda.empty_cache()
    print(f"VOICE_READY: {destination}")


def output_path(args: argparse.Namespace) -> Path:
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else Path.cwd() / f"local_voice_reply_{time.strftime('%Y%m%d_%H%M%S')}.wav"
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
    with tempfile.TemporaryDirectory(prefix=f"codex-{args.engine}-voice-") as temp_directory:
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
                raise FileNotFoundError(f"Pocket voice state does not exist: {voice_state}")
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
        generate_segment=lambda chunk: model.generate_audio(state, chunk, copy_state=True),
        engine_label="Pocket TTS",
        device_label="CPU",
    )


def render_chatterbox(args: argparse.Namespace, text: str) -> Path | None:
    voice_state = resolve_voice_state(args)
    model, torch, np, conditionals_class, device, device_name = load_chatterbox(args)
    if args.check:
        if voice_state:
            if not voice_state.is_file():
                raise FileNotFoundError(f"Chatterbox voice state does not exist: {voice_state}")
            model.conds = conditionals_class.load(voice_state, map_location="cpu").to(device)
            print(
                f"READY: Chatterbox Turbo and voice state loaded from {voice_state} "
                f"on {device_name}."
            )
        else:
            print(f"READY: Chatterbox Turbo model loaded on {device_name}.")
        return None

    if voice_state:
        if not voice_state.is_file():
            raise FileNotFoundError(f"Chatterbox voice state does not exist: {voice_state}")
        model.conds = conditionals_class.load(voice_state, map_location="cpu").to(device)
    else:
        reference = resolve_reference(args)
        if reference is None or not reference.is_file():
            raise FileNotFoundError(
                "Provide an existing --voice-state or an authorized --reference."
            )
        model.prepare_conditionals(str(reference))

    chunks = chunk_text(text, resolved_chunk_chars(args))
    temperature = 0.8 if args.temperature is None else args.temperature

    def generate_segment(chunk: str):
        audio = model.generate(
            chunk,
            temperature=temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
        )
        if device == "cuda":
            torch.cuda.empty_cache()
        return audio

    return write_audio(
        args=args,
        chunks=chunks,
        sample_rate=model.sr,
        torch_module=torch,
        numpy_module=np,
        generate_segment=generate_segment,
        engine_label="Chatterbox Turbo",
        device_label=device_name,
    )


def render(args: argparse.Namespace) -> Path | None:
    if args.list_tags:
        print("\n".join(f"[{tag}]" for tag in sorted(SUPPORTED_CHATTERBOX_TAGS)))
        return None
    if args.prepare_voice:
        prepare_voice(args)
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
            "Pocket TTS is the fast default; Chatterbox Turbo is the expressive HQ option."
        )
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Text to speak.")
    source.add_argument("--text-file", help="UTF-8 text file to speak.")
    parser.add_argument("-o", "--output", help="Destination .wav or .mp3 path.")
    parser.add_argument(
        "--engine",
        choices=("pocket", "chatterbox"),
        default="pocket",
        help="Synthesis engine. Default: pocket.",
    )
    parser.add_argument("--reference", default=None, help="Source voice audio.")
    parser.add_argument("--voice-state", default=None, help="Cached engine-specific voice state.")
    parser.add_argument("--chunk-chars", type=int, default=None)
    parser.add_argument("--pause-ms", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=593)
    parser.add_argument("--prepare-voice", action="store_true")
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
    if (
        not args.prepare_voice
        and not args.check
        and not args.list_tags
        and not args.dry_run
        and not args.voice_state
        and not args.reference
    ):
        raise ValueError("Provide --voice-state or an authorized --reference.")
    if (
        not args.prepare_voice
        and not args.check
        and not args.list_tags
        and args.text is None
        and args.text_file is None
        and sys.stdin.isatty()
    ):
        raise ValueError("Provide --text, --text-file, or piped UTF-8 text.")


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
