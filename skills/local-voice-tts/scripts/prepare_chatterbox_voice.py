#!/usr/bin/env python3
"""Bake an authorized reference recording into a Chatterbox Turbo GGUF voice.

This is intentionally a separate, one-time path.  It uses the official Python
model to extract Turbo conditionals, then writes the tiny profile consumed by
the native Q8 inference runtime.  Normal synthesis never imports PyTorch.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np


def _as_numpy(value: object, dtype: np.dtype) -> np.ndarray:
    tensor = value.detach().cpu() if hasattr(value, "detach") else value
    return np.ascontiguousarray(np.asarray(tensor, dtype=dtype))


def convert_conditionals(
    source: Path, destination: Path, attestation: str, reference_name: str
) -> None:
    import gguf
    import torch

    raw = torch.load(source, map_location="cpu", weights_only=True)
    t3 = raw["t3"]
    gen = raw["gen"]
    speaker_emb = _as_numpy(t3["speaker_emb"], np.float32)
    speech_prompt = _as_numpy(t3["cond_prompt_speech_tokens"], np.int32).reshape(-1)
    prompt_token = _as_numpy(gen["prompt_token"], np.int32).reshape(-1)
    prompt_feat = _as_numpy(gen["prompt_feat"], np.float32)
    if prompt_feat.ndim == 3 and prompt_feat.shape[0] == 1:
        prompt_feat = np.ascontiguousarray(prompt_feat[0])
    embedding = _as_numpy(gen["embedding"], np.float32)
    if embedding.ndim == 1:
        embedding = embedding[None, :]
    emotion = t3.get("emotion_adv", 0.5)
    if hasattr(emotion, "detach"):
        emotion = float(emotion.detach().float().mean().item())
    else:
        emotion = float(emotion)

    if speaker_emb.shape != (1, 256):
        raise RuntimeError(f"Unexpected speaker embedding shape: {speaker_emb.shape}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(destination), arch="chatterbox-voice")
    writer.add_name(destination.stem)
    writer.add_description(
        f"Authorized Chatterbox Turbo voice derived from {reference_name}"
    )
    writer.add_float32("chatterbox.conds.emotion_adv", emotion)
    writer.add_uint32("chatterbox.conds.gen_prompt_token_len", int(prompt_token.size))
    writer.add_bool("crispasr.voice.cloned_from_recording", True)
    writer.add_string("crispasr.voice.consent_attestation", attestation)
    writer.add_tensor(
        "conds.t3.speaker_emb", speaker_emb, raw_dtype=gguf.GGMLQuantizationType.F32
    )
    writer.add_tensor(
        "conds.t3.speech_prompt_tokens",
        speech_prompt,
        raw_dtype=gguf.GGMLQuantizationType.I32,
    )
    writer.add_tensor(
        "conds.gen.prompt_token", prompt_token, raw_dtype=gguf.GGMLQuantizationType.I32
    )
    writer.add_tensor(
        "conds.gen.prompt_feat", prompt_feat, raw_dtype=gguf.GGMLQuantizationType.F32
    )
    writer.add_tensor(
        "conds.gen.embedding", embedding, raw_dtype=gguf.GGMLQuantizationType.F32
    )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def prepare(reference: Path, destination: Path, device: str, attestation: str) -> None:
    import torch
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    if device == "auto":
        selected = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        selected = device
    if selected == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for voice preparation but is unavailable."
        )
    if selected == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    print(f"Loading the one-time Chatterbox voice baker on {selected}.")
    model = ChatterboxTurboTTS.from_pretrained(device=selected)
    model.prepare_conditionals(str(reference))
    if model.conds is None:
        raise RuntimeError("Chatterbox Turbo did not create a conditioning state.")
    with tempfile.TemporaryDirectory(
        prefix="local-voice-chatterbox-bake-"
    ) as temporary:
        state = Path(temporary) / "conditionals.pt"
        model.conds.save(state)
        convert_conditionals(state, destination, attestation, reference.name)
    if selected == "cuda":
        torch.cuda.empty_cache()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--confirm-voice-rights", action="store_true")
    parser.add_argument(
        "--consent-attestation", default="User confirmed lawful voice-cloning rights."
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.confirm_voice_rights:
        raise SystemExit(
            "Pass --confirm-voice-rights only when you have explicit lawful permission "
            "to clone the supplied voice."
        )
    reference = args.reference.expanduser().resolve()
    destination = args.output.expanduser().resolve()
    if not reference.is_file():
        raise SystemExit(f"Reference audio does not exist: {reference}")
    if destination.suffix.lower() != ".gguf":
        raise SystemExit("Chatterbox voice output must end in .gguf.")
    if destination.exists() and not args.force:
        raise SystemExit(
            f"Voice output already exists (pass --force to replace it): {destination}"
        )

    prepare(reference, destination, args.device, args.consent_attestation)
    print(
        f"VOICE_GGUF_READY: {destination} ({destination.stat().st_size / 1024:.1f} KiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
