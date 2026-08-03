---
name: local-voice-tts
description: Create fully local English voice-cloned WAV or compact MP3 audio with optimized Chatterbox Turbo Q8 by default, including reaction tags, long-form rendering, finite batching, streaming PCM, and an optional CPU Pocket TTS fallback. Use when the user asks to speak, narrate, read, answer by voice, or clone a voice they are lawfully authorized to use.
---

# Local Voice TTS

Use native Chatterbox Turbo Q8 by default when expressive tags matter. Use the optimized native Pocket engine when the user requests the fastest complete-file delivery, CPU-only operation, or lower GPU contention. On the target laptop, Pocket delivered the three-case Emily corpus at 4.56x real time versus 1.61x for Chatterbox.

Clone only voices for which the user has explicit lawful permission. Never present synthesized audio as an authentic recording.

## One-time setup

Install/cache both inference engines:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine all
```

Add the one-time custom-voice baker when required:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine chatterbox -InstallVoiceBaker
```

Normal Chatterbox inference is native Q8, requires no PyTorch import, and is offline after setup. The bundled default is the CC0 Emily evaluation voice—not a proprietary character voice.

## Synthesize

Default Chatterbox voice and compact MP3:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --text "That worked. [chuckle] Completely local." --output "C:\audio\reply.mp3"
```

Lossless output:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --text "Lossless delivery." --output "C:\audio\reply.wav"
```

Use a prepared authorized voice:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --text "My local voice." --voice-state "C:\audio\voices\my-voice.chatterbox.gguf" --output "C:\audio\reply.mp3"
```

For one-off cloning, replace `--voice-state` with `--reference` and add `--confirm-voice-rights`. The first use bakes and content-addresses a reusable GGUF profile; later uses load the cached profile.

For long text, use `--text-file`. One native process receives the entire task, manages its internal sentence work with one loaded model, writes one asset, and exits. Nothing remains resident between separate requests.

## Prepare a reusable voice

Prepare both engine formats from a clean authorized 6–30 second recording:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\prepare-voice.ps1" -Reference "C:\audio\authorized_voice.wav" -OutputDirectory "C:\audio\voices" -Name "my-voice" -Engine all -ConfirmVoiceRights
```

This creates `my-voice.chatterbox.gguf` and `my-voice.pocket.json`. The Pocket profile points to a content-addressed cached reference; it does not duplicate a multi-megabyte tensor state. The PyTorch Chatterbox voice baker is a one-time preparation dependency and is not used during native inference.

## Batch without repeated model loads

Create JSON or JSONL such as:

```json
{"name":"greeting","text":"Hello there."}
{"name":"reaction","text":"That is excellent. [laugh]"}
```

Then run:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --batch-file "C:\audio\batch.jsonl" --batch-output-dir "C:\audio\rendered"
```

The helper starts one loopback-only temporary model server for that finite batch, delivers each MP3/WAV, and always stops the server afterward.

## Stream PCM

`--stream` writes raw 24 kHz mono signed-16-bit little-endian PCM to stdout. Use a binary-safe shell such as PowerShell 7:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --text "Stream this sentence." --stream |
  ffplay -nodisp -autoexit -f s16le -ar 24000 -ac 1 -
```

Streaming can start playback before the complete asset exists. For normal Codex delivery, prefer a complete MP3 or WAV that can be verified and attached.

## Expressive tags

Use these Chatterbox Turbo tags sparingly:

`[clear throat]`, `[sigh]`, `[shush]`, `[cough]`, `[groan]`, `[sniff]`, `[gasp]`, `[chuckle]`, `[laugh]`

Do not use tags with Pocket; it may pronounce them.

## Memory and quality controls

- Default: Q8 (`--quant q8`), ~1.6 GB measured peak VRAM, best tested quality/speed trade-off.
- Tight VRAM: Q4 (`--quant q4`) after `setup.ps1 -ChatterboxQuant q4`; lower fidelity and not faster on this GPU.
- OOM: the helper automatically retries once with S3Gen/decoder on CPU.
- CPU only: `--device cpu`, slow but fully local.
- MP3 default: LAME V0 with explicit AI-generated metadata, about 4.4× smaller than PCM in testing.
- WAV: lossless and best when downstream provenance/watermark inspection matters.

## Optimized Pocket CPU engine

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine pocket --text "Fast CPU-only speech." --output "C:\audio\reply.mp3"
```

The validated Pocket path is PocketTTS.cpp + ONNX Runtime INT8 with 8 CPU threads, two flow steps, seed 593, cached reference/KV state, and LAME V0 MP3 delivery. It uses no GPU VRAM. Each normal request starts one process, keeps the model loaded for all internal sentence chunks, atomically delivers one asset, and exits. A finite `--batch-file` reuses one temporary loopback server and always shuts it down afterward.

Pocket does not implement Chatterbox reaction tags; write emotion with natural wording and punctuation. Cold raw-PCM TTFA measured 0.98 s. A warm first chunk can be much faster, but the skill intentionally leaves no resident process between separate real-world requests.

Use a prepared Pocket profile:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine pocket --text "Prepared local voice." --voice-state "C:\audio\voices\my-voice.pocket.json" --output "C:\audio\reply.mp3"
```

Pocket's gated weights require accepted Hugging Face terms during setup. Legacy `.pocket.safetensors` states belong to the old Python engine and must be recreated once as `.pocket.json` profiles.

## Programmatic API

Add the skill's `scripts` directory to `sys.path`, then call:

```python
from speak import generate  # Chatterbox

path = generate(
    "A direct local API call. [chuckle]",
    voice=None,                 # bundled CC0 default
    reference_audio=None,       # or an authorized recording
    output=r"C:\audio\reply.mp3",
)
```

Pocket exposes the same simple call from `pocket_native.py`:

```python
from pocket_native import generate

path = generate(
    "A fast local CPU call.",
    voice=None,                 # bundled CC0 Emily reference
    reference_audio=None,       # or an authorized recording
    output=r"C:\audio\pocket-reply.mp3",
)
```

## Deliver

Verify that the output has non-zero duration with `ffprobe`, then return the absolute path as playable audio. Chatterbox output is AI-generated; preserve the file metadata and disclose that it is synthetic.
