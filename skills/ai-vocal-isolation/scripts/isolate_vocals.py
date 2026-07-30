#!/usr/bin/env python3
"""Extract the vocal stem with torchaudio's pretrained Hybrid Demucs bundle."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
import torchaudio
from torchaudio.pipelines import HDEMUCS_HIGH_MUSDB


def choose_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but this PyTorch runtime cannot access it.")
        return torch.device("cuda")
    if torch.cuda.is_available():
        total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if total_gib >= 6.0:
            return torch.device("cuda")
    return torch.device("cpu")


def convert_input(source: Path, destination: Path, sample_rate: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required but was not found on PATH.")
    command = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]
    subprocess.run(command, check=True)


def overlap_add_vocals(
    model: torch.nn.Module,
    waveform: torch.Tensor,
    sample_rate: int,
    device: torch.device,
    segment_seconds: float,
    overlap_seconds: float,
) -> torch.Tensor:
    """Run overlapping chunks and average their linear fades on CPU."""
    length = waveform.shape[-1]
    segment = max(int(segment_seconds * sample_rate), sample_rate)
    overlap = max(int(overlap_seconds * sample_rate), 1)
    if overlap >= segment:
        raise ValueError("Overlap must be shorter than the segment.")
    step = segment - overlap

    source_names = list(model.sources)
    try:
        vocals_index = source_names.index("vocals")
    except ValueError as exc:
        raise RuntimeError(f"Model does not expose a vocals source: {source_names}") from exc

    output = torch.zeros(waveform.shape[0], length, dtype=torch.float32)
    weights = torch.zeros(length, dtype=torch.float32)
    starts = list(range(0, length, step))
    total = len(starts)

    for number, start in enumerate(starts, 1):
        end = min(start + segment, length)
        chunk = waveform[:, start:end]
        print(f"Separating segment {number}/{total} ({start / sample_rate:.1f}-{end / sample_rate:.1f}s).")
        with torch.inference_mode():
            separated = model(chunk.unsqueeze(0).to(device))
            vocal = separated[0, vocals_index, :, : end - start].detach().cpu()

        envelope = torch.ones(end - start, dtype=torch.float32)
        fade_length = min(overlap, envelope.numel())
        if start > 0 and fade_length:
            envelope[:fade_length] = torch.linspace(0.0, 1.0, fade_length)
        if end < length and fade_length:
            envelope[-fade_length:] = torch.minimum(
                envelope[-fade_length:],
                torch.linspace(1.0, 0.0, fade_length),
            )
        output[:, start:end] += vocal * envelope.unsqueeze(0)
        weights[start:end] += envelope

        if end == length:
            break

    return output / weights.clamp_min(1e-8).unsqueeze(0)


def write_pcm16_wav(path: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    samples = waveform.detach().cpu().clamp(-1.0, 1.0).numpy().T
    pcm = (samples * 32767.0).astype("<i2", copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm.tobytes())


def read_pcm16_wav(path: Path) -> tuple[torch.Tensor, int]:
    with wave.open(str(path), "rb") as reader:
        channels = reader.getnchannels()
        sample_width = reader.getsampwidth()
        sample_rate = reader.getframerate()
        frames = reader.readframes(reader.getnframes())
    if sample_width != 2:
        raise RuntimeError(f"Expected 16-bit PCM WAV, got {sample_width * 8}-bit audio.")
    samples = np.frombuffer(frames, dtype="<i2").copy()
    waveform = torch.from_numpy(samples.reshape(-1, channels).T).float() / 32768.0
    return waveform, sample_rate


def encode_output(wav_path: Path, output_path: Path) -> None:
    suffix = output_path.suffix.lower()
    if suffix == ".wav":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(wav_path, output_path)
        return
    if suffix != ".mp3":
        raise ValueError("Output must end in .wav or .mp3.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for MP3 output but was not found on PATH.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(output_path),
        ],
        check=True,
    )


def isolate(args: argparse.Namespace) -> Path:
    source = Path(args.input).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input file does not exist: {source}")
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else source.with_name(f"{source.stem}_vocals_isolated.wav")
    )
    if output.suffix.lower() not in {".wav", ".mp3"}:
        raise ValueError("Output must end in .wav or .mp3.")

    bundle = HDEMUCS_HIGH_MUSDB
    device = choose_device(args.device)
    checkpoint = Path(torch.hub.get_dir()) / "torchaudio" / bundle._model_path
    if not checkpoint.is_file():
        raise RuntimeError(
            "The Hybrid Demucs checkpoint is not cached. "
            "Run scripts\\setup.ps1 once while online."
        )
    print(f"Loading Hybrid Demucs on {device}.")
    model = bundle.get_model().to(device).eval()

    with tempfile.TemporaryDirectory(prefix="codex-vocals-") as temp_directory:
        temp_root = Path(temp_directory)
        converted = temp_root / "input.wav"
        rendered = temp_root / "vocals.wav"
        convert_input(source, converted, bundle.sample_rate)
        waveform, sample_rate = read_pcm16_wav(converted)
        if sample_rate != bundle.sample_rate:
            raise RuntimeError(
                f"FFmpeg produced {sample_rate} Hz audio; expected {bundle.sample_rate} Hz."
            )

        reference = waveform.mean(dim=0)
        standard_deviation = reference.std().clamp_min(1e-8)
        normalized = (waveform - reference.mean()) / standard_deviation
        vocals = overlap_add_vocals(
            model,
            normalized,
            bundle.sample_rate,
            device,
            args.segment,
            args.overlap,
        )
        vocals = vocals * standard_deviation + reference.mean()
        write_pcm16_wav(rendered, vocals, bundle.sample_rate)
        encode_output(rendered, output)

    print(f"SUCCESS: {output}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract a vocal stem with Hybrid Demucs.")
    parser.add_argument("input", help="Input audio or video path.")
    parser.add_argument("-o", "--output", help="Output .wav or .mp3 path.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--segment", type=float, default=8.0, help="Inference segment length in seconds.")
    parser.add_argument("--overlap", type=float, default=1.0, help="Crossfade overlap in seconds.")
    return parser


def main() -> int:
    try:
        isolate(build_parser().parse_args())
        return 0
    except (FileNotFoundError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
