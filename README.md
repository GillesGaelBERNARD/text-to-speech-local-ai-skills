# Local AI Audio Skills

Two installable Codex skills for fully local audio work on Windows and low specs devices :

| Skill | Purpose | Runtime |
|---|---|---|
| `local-voice-tts` | Voice-cloned TTS with fast Pocket TTS or expressive Chatterbox Turbo | Pocket: CPU; Chatterbox: NVIDIA CUDA or slow CPU fallback |
| `ai-vocal-isolation` | Vocal/speech stem extraction with Hybrid Demucs | CPU by default; CUDA on supported systems |

Model weights are downloaded during one-time setup and cached locally. After setup, synthesis and source separation work without internet access or cloud inference.

## Requirements

- Windows 10 or 11
- PowerShell
- Python 3.11 and 3.12 available through `py` or `uv`
- FFmpeg on `PATH`
- `uv` recommended
- NVIDIA GPU optional; Chatterbox Turbo was tested on an RTX 3050 Ti Laptop GPU with 4 GB VRAM
- Several gigabytes of free disk space for Python, PyTorch, and model caches

## Install the Codex skills

Clone the repository, then run:

```powershell
.\install-skills.ps1
```

To replace existing copies intentionally:

```powershell
.\install-skills.ps1 -Force
```

Restart Codex after installing or updating skills.

## Set up local models

For the complete installation, model-cache, voice-cleaning, reusable-state export, offline-verification, and troubleshooting workflow, see [Model and engine setup](docs/setup.md).

TTS:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine all -ChatterboxBackend auto
```

Pocket voice cloning requires accepting the conditions for `kyutai/pocket-tts` on Hugging Face. Authenticate with `huggingface-cli login` or expose `HF_TOKEN` only for the setup process. Never commit tokens.

Vocal isolation:

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\setup.ps1"
```

The setup scripts prefetch all required weights. Later runs default to offline model loading.

## TTS quick start

Prepare reusable voice states from a recording you are authorized to clone:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\prepare-voice.ps1" -Reference "C:\audio\my_voice.wav" -OutputDirectory "C:\audio\voices" -Name "my-voice" -Engine all -ConfirmVoiceRights
```

This produces:

```text
my-voice.pocket.safetensors
my-voice.chatterbox.pt
```

The individual engine commands are:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine pocket --prepare-voice --reference "C:\audio\my_voice.wav" --voice-state "C:\audio\my_voice_pocket.safetensors" --confirm-voice-rights

& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine chatterbox --prepare-voice --reference "C:\audio\my_voice.wav" --voice-state "C:\audio\my_voice_chatterbox.pt" --confirm-voice-rights
```

Load only Chatterbox `.pt` voice states you created or obtained from a trusted source.

Generate with Pocket, the default fast engine:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --text "Hello from a completely local model." --voice-state "C:\audio\my_voice_pocket.safetensors" --output "C:\audio\reply.wav"
```

Generate expressive speech with Chatterbox Turbo:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine chatterbox --text "That worked. [chuckle] Completely local." --voice-state "C:\audio\my_voice_chatterbox.pt" --output "C:\audio\reply_hq.wav"
```

Chatterbox Turbo supports `[clear throat]`, `[sigh]`, `[shush]`, `[cough]`, `[groan]`, `[sniff]`, `[gasp]`, `[chuckle]`, and `[laugh]`. It embeds Resemble AI's neural watermark.

Both engines split long text at natural boundaries, keep the selected model loaded, and join the segments into one WAV or MP3.

## Vocal-isolation quick start

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\isolate-vocals.ps1" "C:\audio\mixed_audio.mp3" --output "C:\audio\vocals.wav"
```

Supported inputs include common audio formats and MP4/MKV/AVI video. Outputs are WAV or MP3.

## Benchmarks and audio comparisons

See [the Emily evaluation pack](examples/emily/README.md) for:

- original versus Hybrid Demucs-isolated reference audio (CC0 campfire + guitar mix);
- a neutral voice-identity comparison;
- an expressive comparison using Chatterbox reaction tags;
- a longer narration/continuity comparison.

Measured on an AMD Ryzen 9 5900HS and NVIDIA RTX 3050 Ti Laptop GPU:

| Test | Pocket render / audio | Chatterbox render / audio |
|---|---:|---:|
| Neutral | 13.67 s / 12.05 s | 50.72 s / 12.94 s |
| Expressive | 22.91 s / 17.09 s | 69.39 s / 19.97 s |
| Long narration | 40.05 s / 41.06 s | 80.75 s / 39.29 s |

Wall time includes a fresh model load for each file. Listening samples were loudness-matched near −24 LUFS after timing.

## Offline behavior

One-time setup requires internet to install packages and retrieve official model weights. Normal inference sets Hugging Face offline mode and uses local model/voice caches. FFmpeg processing is also local.

The Codex service itself may require connectivity to compose an answer, but the included scripts can synthesize supplied text or isolate supplied audio without Codex or internet.

## Responsible use

Only clone a voice when you have explicit lawful permission. Do not use these tools for impersonation, fraud, deception, harassment, privacy invasion, or to present synthetic speech as a genuine recording.

Pocket TTS's gated model terms specifically prohibit unauthorized voice impersonation and cloning. The TTS helper therefore requires `--confirm-voice-rights` whenever it processes a new reference recording.

The Emily demo pack uses only CC0 / public-domain audio. For your own projects, use a clean, consented recording.

## Upstream projects and model terms

- [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) — package code under MIT; gated model weights under their published model terms/license.
- [Pocket TTS model card](https://huggingface.co/kyutai/pocket-tts) — review and accept before downloading voice-cloning weights.
- [Chatterbox](https://github.com/resemble-ai/chatterbox) — MIT.
- [Torchaudio Hybrid Demucs](https://docs.pytorch.org/audio/stable/tutorials/hybrid_demucs_tutorial.html) — model pipeline used for local vocal isolation.

No upstream model weights are committed to this repository.

## License

Repository code and documentation are licensed under MIT. Example audio under `examples/emily/` is CC0-sourced; see [NOTICE.md](NOTICE.md) and [`examples/emily/reference/SOURCES.md`](examples/emily/reference/SOURCES.md).
