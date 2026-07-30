---
name: ai-vocal-isolation
description: Isolate a vocal, speech, or singing stem from local audio and video with the fully local PyTorch Hybrid Demucs model. Use when the user asks to extract a voice, remove background music or instruments, create a clean voice-cloning reference, or produce a vocal-only WAV or MP3 from MP3, WAV, FLAC, M4A, AAC, OGG, MP4, MKV, or AVI input.
---

# AI Vocal Isolation

Run the bundled Hybrid Demucs helper. Treat the result as an estimated stem: source separation can leave faint accompaniment or remove overlapping voice frequencies.

## One-time setup

Install the isolated runtime and prefetch the official model checkpoint:

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\setup.ps1"
```

Setup requires internet once. Subsequent isolation runs use the cached model and require no cloud service.

## Isolate

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\isolate-vocals.ps1" "C:\audio\input.mp3"
```

Pass an explicit output path when useful:

```powershell
& "$env:USERPROFILE\.codex\skills\ai-vocal-isolation\scripts\isolate-vocals.ps1" "C:\audio\input.mp4" --output "C:\audio\voice.wav"
```

Supported outputs are WAV and MP3. The default is `<input>_vocals_isolated.wav` beside the source.

The helper converts supported media with FFmpeg, processes long recordings in overlapping chunks, and uses CUDA only when the installed runtime and GPU memory permit it.

## Deliver

Verify the output exists and has non-zero duration. Return user-facing audio with:

```markdown
![audio](C:\absolute\path\voice.wav)
```
