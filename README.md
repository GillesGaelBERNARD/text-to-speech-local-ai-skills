# Local AI audio skills

Two installable Codex skills for fully local audio work on Windows 11 and modest hardware:

| Skill | Purpose | Runtime |
|---|---|---|
| `local-voice-tts` | Optimized voice-cloned TTS: expressive Chatterbox Turbo Q8 plus the faster native Pocket TTS path | Chatterbox: native NVIDIA CUDA or CPU; Pocket: native ONNX INT8 CPU |
| `ai-vocal-isolation` | Vocal/speech stem extraction with Hybrid Demucs | CPU by default; CUDA on larger GPUs |

Model weights are downloaded during one-time setup and cached locally. Normal synthesis and source separation then work without cloud inference. The bundled demonstration/default voice is the repository's CC0 Emily profile; the implementation is character-neutral.

## Recommended configuration for RTX 3050 Ti 4 GB

Use native Chatterbox Turbo Q8_0 through pinned CrispASR 0.8.25:

- measured peak VRAM: 1,594 MB;
- three isolated tasks: 46.76 seconds wall for 75.32 seconds of delivered audio (1.611× aggregate real time);
- no resident model between separate tasks;
- long input remains one process, so internal sentence work does not reload the model;
- LAME V0 MP3 by default; lossless WAV on request;
- automatic decoder-on-CPU retry after a GPU OOM.

Q4 is a lower-memory fallback, not the quality/speed default. The official PyTorch implementation remains useful only as the one-time custom-voice baker; it is no longer the inference engine.

For maximum delivery speed when reaction tags are not required, use the optimized Pocket path:

- PocketTTS.cpp + ONNX Runtime INT8, 8 CPU threads, two flow steps, seed 593;
- three isolated Emily tasks: 16.82 seconds wall for 76.74 seconds of delivered audio (4.56x aggregate real time);
- 0.98 second true cold time-to-first streamed audio, down from 5.54 seconds;
- 320 MB peak process-tree RAM and no GPU VRAM;
- no resident model between separate tasks; long-form chunks share one load inside the active task.

## Requirements

- Windows 10 or 11 (benchmarked on Windows 11)
- PowerShell
- Python 3.11 and 3.12 through `py` or `uv`
- FFmpeg on `PATH`
- CMake and Visual Studio 2022 C++ Build Tools for the one-time optimized Pocket build
- NVIDIA driver with CUDA 12-compatible support for the recommended backend
- `uv` recommended
- 32 GB RAM recommended for installing/preparing every engine; native Chatterbox inference uses much less

## Install the Codex skills

Clone the repository, then run:

```powershell
.\install-skills.ps1
```

To intentionally replace existing copies:

```powershell
.\install-skills.ps1 -Force
```

This updates `local-voice-tts` and `ai-vocal-isolation` only. It does not install, modify, or depend on any character-specific voice skill. Restart Codex after installation.

## Set up local models

Recommended complete inference setup:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine all -ChatterboxBackend auto -ChatterboxQuant q8
```

Add custom Chatterbox voice preparation support when needed:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine chatterbox -InstallVoiceBaker
```

The voice baker is separate because its official PyTorch environment consumes several gigabytes but is not needed for normal inference. See [the full setup guide](docs/setup.md).

Pocket voice cloning requires accepting the conditions for `kyutai/pocket-tts` on Hugging Face. Authenticate only for setup with `huggingface-cli login` or `HF_TOKEN`; never commit tokens.

Normal inference is offline and launches native engines/FFmpeg with credential-like environment variables removed. Benchmark reports store repository-relative paths and redact user-profile prefixes. Generated `.pocket.json` / `.chatterbox.gguf` profiles and common private-key formats are ignored by Git by default.

Vocal isolation:

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\setup.ps1"
```

## Quick start

The included CC0 Emily GGUF profile makes Chatterbox usable immediately after model setup:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --text "That worked. [chuckle] Completely local." --output "C:\audio\reply.mp3"
```

Prepare a reusable authorized voice:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\prepare-voice.ps1" `
  -Reference "C:\audio\my_voice.wav" `
  -OutputDirectory "C:\audio\voices" `
  -Name "my-voice" `
  -Engine all `
  -ConfirmVoiceRights
```

This produces:

```text
my-voice.chatterbox.gguf
my-voice.pocket.json
```

Generate with the prepared Chatterbox voice:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" `
  --text "A local cloned voice. [laugh]" `
  --voice-state "C:\audio\voices\my-voice.chatterbox.gguf" `
  --output "C:\audio\reply.mp3"
```

Supported tags are `[clear throat]`, `[sigh]`, `[shush]`, `[cough]`, `[groan]`, `[sniff]`, `[gasp]`, `[chuckle]`, and `[laugh]`.

Use `--text-file` for long text. Use `--batch-file` with JSON/JSONL to keep one temporary model loaded across several utterances, or `--stream` for raw 24 kHz mono PCM. See the installed skill instructions for complete examples.

## Three-pair Pocket benchmark

The optimized Pocket engine uses exactly the configuration first validated in the Karlach skill, with only the authorized reference changed to the repository's CC0 Emily asset. Every cell below is a separate cold OS process. The complete MP3 exists and the process has exited before wall time stops; nothing remains resident between cases.

| Case | Previous Python wall / audio | Optimized native INT8 wall / audio | Wall speedup | New cold real-time | Peak RAM |
|---|---:|---:|---:|---:|---:|
| Neutral | 11.405 / 12.00 s | 3.607 / 14.21 s | 3.16x | 3.94x | 305 MB |
| Expressive | 13.079 / 17.04 s | 4.866 / 21.13 s | 2.69x | 4.34x | 316 MB |
| Long narration | 22.811 / 41.00 s | 8.352 / 41.40 s | 2.73x | 4.96x | 320 MB |
| **Total** | **47.296 / 70.04 s** | **16.825 / 76.74 s** | **2.81x** | **4.56x** | **320 MB** |

The optimized corpus is 879,282 bytes versus 1,405,572 bytes for the fresh Python rerun: 37.4% smaller. The [Emily evaluation pack](examples/emily/README.md) contains all three before/after listening pairs, raw telemetry, and the ASR sanity check.

Reproduce both isolated Pocket backends with `tools/benchmark_pocket.py`; measure cold stream TTFA with `tools/benchmark_pocket_ttfa.py`. The legacy baseline requires its former Python environment and voice state, while the optimized run uses the setup-prepared Emily cache.

## Three-pair Chatterbox benchmark

The [Emily evaluation pack](examples/emily/README.md) keeps the previous and optimized Chatterbox files side by side. All voice/reference audio is CC0-sourced.

Measured on Windows 11, Ryzen 9 5900HS, RTX 3050 Ti Laptop 4 GB, and 32 GB RAM. Every Chatterbox cell is a separate cold process; no model remains loaded between cells.

| Case | Previous PyTorch wall / audio | Optimized Q8 wall / audio | Wall speedup | New cold real-time | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Neutral | 50.72 / 12.94 s | 8.710 / 12.32 s | 5.82× | 1.414× | 1,572 MB |
| Expressive | 69.39 / 19.97 s | 13.405 / 20.64 s | 5.18× | 1.540× | 1,584 MB |
| Long narration | 80.75 / 39.29 s | 24.645 / 42.36 s | 3.28× | 1.719× | 1,594 MB |
| **Total** | **200.86 / 72.20 s** | **46.760 / 75.32 s** | **4.30×** | **1.611×** | **1,594 MB** |

The optimized delivered corpus is 830,673 bytes versus 1,445,412 bytes for the previous Chatterbox MP3s: 42.5% smaller. All new outputs were finite, had 0.0% clipped samples, and returned the GPU to its 9 MB desktop baseline before the next task.

Reproduce the isolated optimized run:

```powershell
python -m pip install -r .\tools\requirements-benchmark.txt
python .\tools\benchmark_chatterbox.py
```

Fast code-only regression checks (no model download):

```powershell
python -m pip install pytest ruff
ruff check .\skills\local-voice-tts\scripts .\tools .\tests
ruff format --check .\skills\local-voice-tts\scripts .\tools .\tests
python -m pytest -q
```

`time_to_first_delivered_bytes_seconds` in the raw report measures when a complete-file request first exposes its final asset; for these atomic MP3 deliveries it is effectively full delivery time. A separate cold raw-PCM probe reached first audio in 2.560 seconds and completed 12.41 seconds of audio in 8.532 seconds. Sub-200 ms cold TTFA is not realistic for this autoregressive model/hardware combination.

## Vocal-isolation quick start

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\isolate-vocals.ps1" "C:\audio\mixed_audio.mp3" --output "C:\audio\vocals.wav"
```

Supported inputs include common audio formats and MP4/MKV/AVI video. Outputs are WAV or MP3.

## Responsible use

Only clone a voice with explicit lawful permission. Do not use these tools for impersonation, fraud, deception, harassment, privacy invasion, or to present synthetic speech as a genuine recording.

The TTS helper requires `--confirm-voice-rights` whenever it processes a new reference recording. Compact MP3s carry explicit AI-generated metadata. Prefer WAV when downstream watermark/provenance inspection is more important than storage.

## Upstream projects and model terms

- [CrispASR](https://github.com/CrispStrobe/CrispASR) — pinned native Chatterbox runtime; MIT release license and bundled third-party notices apply.
- [Chatterbox](https://github.com/resemble-ai/chatterbox) — MIT; Resemble AI model terms apply.
- [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) — MIT package code; gated model weights under published terms.
- [Torchaudio Hybrid Demucs](https://docs.pytorch.org/audio/stable/tutorials/hybrid_demucs_tutorial.html) — local vocal isolation pipeline.

No upstream model weights are committed. Repository code/documentation are MIT. Example audio and the bundled Emily voice profile are CC0-derived; see [NOTICE.md](NOTICE.md) and [source provenance](examples/emily/reference/SOURCES.md).
