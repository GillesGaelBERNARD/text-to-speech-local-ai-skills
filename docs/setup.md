# Model and engine setup

This guide installs every runtime and model required by the two Codex skills. Downloads happen only during setup; normal inference is local and offline.

## 1. Prerequisites

Install:

- Windows 10 or 11;
- PowerShell;
- Python 3.11 and 3.12, or `uv`;
- FFmpeg available as `ffmpeg.exe` on `PATH`;
- Git for cloning this repository.

An NVIDIA GPU is optional. Pocket TTS runs on CPU. Chatterbox Turbo uses CUDA when available and falls back to CPU. Hybrid Demucs defaults to CPU on GPUs with less than 6 GB VRAM.

## 2. Install the skills

From the repository root:

```powershell
.\install-skills.ps1
```

Use `-Force` only when intentionally replacing existing copies.

Restart Codex after installing.

## 3. Authorize Pocket TTS

Pocket's voice-cloning weights are gated:

1. Open `https://huggingface.co/kyutai/pocket-tts`.
2. Accept the model conditions.
3. Authenticate locally with `huggingface-cli login`, or expose `HF_TOKEN` only in the setup shell.

Do not write a token into a script, Markdown file, `.env` file committed to Git, or command transcript.

## 4. Install and cache both TTS engines

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine all -ChatterboxBackend auto
```

This creates isolated runtimes under:

```text
%USERPROFILE%\.codex\runtimes\local-voice-tts\pocket
%USERPROFILE%\.codex\runtimes\local-voice-tts\chatterbox
```

It installs:

- Python 3.12, CPU PyTorch, and Pocket TTS 2.1;
- Python 3.11, CPU or CUDA PyTorch 2.6, and Chatterbox TTS 0.1.7;
- Resemble Perth watermark support required by Chatterbox;
- official Pocket and Chatterbox model weights.

Run only one engine when preferred:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine pocket
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine chatterbox -ChatterboxBackend cu124
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine chatterbox -ChatterboxBackend cpu
```

## 5. Install and cache Hybrid Demucs

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\setup.ps1"
```

The default `auto` backend uses CPU unless an NVIDIA GPU with at least 6 GB VRAM is detected. Override explicitly when needed:

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\setup.ps1" -TorchBackend cpu
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\setup.ps1" -TorchBackend cu124
```

Setup downloads and verifies Torchaudio's Hybrid Demucs checkpoint.

## 6. Clean a source reference

Use 6–30 seconds of clear speech with minimal overlapping speakers. Extract vocals when music or ambience is present:

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\isolate-vocals.ps1" "C:\audio\source.mp3" --output "C:\audio\source_isolated.wav"
```

Listen to the result. Source separation can introduce artifacts; use the cleanest available reference.

## 7. Export reusable voice states

Only process a voice when you have explicit lawful permission.

Export both engine formats with one command:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\prepare-voice.ps1" -Reference "C:\audio\source_isolated.wav" -OutputDirectory "C:\audio\voices" -Name "my-authorized-voice" -Engine all -ConfirmVoiceRights
```

This creates:

```text
my-authorized-voice.pocket.safetensors
my-authorized-voice.chatterbox.pt
```

Pocket's safetensors state avoids recomputing its audio prompt. Chatterbox's `.pt` state stores reusable speaker and reference conditionals. Both make later generation faster.

Treat Chatterbox `.pt` files like executable Python artifacts: load only files you created or received from a trusted source.

## 8. Verify offline loading

Disconnect from the internet or set the official offline switches, then load each model and voice state:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine pocket --check --voice-state "C:\audio\voices\my-authorized-voice.pocket.safetensors"

& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine chatterbox --check --voice-state "C:\audio\voices\my-authorized-voice.chatterbox.pt"
```

Normal synthesis already enables Hugging Face offline mode unless `--allow-download` is explicitly provided.

## 9. Troubleshooting

- **Pocket says cloning weights are unavailable:** accept the Hugging Face conditions, authenticate, and rerun Pocket setup.
- **Chatterbox reports CUDA unavailable:** update the NVIDIA driver or rerun setup with `-ChatterboxBackend cpu`; use `--device cpu` for synthesis.
- **Chatterbox runs out of VRAM:** close GPU-heavy applications or use Pocket.
- **FFmpeg is missing:** install FFmpeg and add its `bin` directory to `PATH`.
- **A voice state will not load:** recreate it with the same pinned engine version.
