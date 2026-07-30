---
name: local-voice-tts
description: Create fully local English voice-cloned WAV or MP3 audio from supplied text using fast CPU-based Pocket TTS by default or expressive Chatterbox Turbo with native reaction tags. Use when the user asks to speak, narrate, read, or answer by voice; clone a voice they are lawfully authorized to use; compare local TTS engines; or render long text as one audio file without cloud inference.
---

# Local Voice TTS

Use Pocket TTS by default. Use Chatterbox Turbo when the user explicitly prioritizes voice similarity, dramatic delivery, or paralinguistic reactions.

Clone only voices for which the user has explicit lawful permission. Never present synthesized audio as an authentic recording.

## One-time setup

Install and cache both engines:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine all -ChatterboxBackend auto
```

Pocket's gated voice-cloning weights require the user to accept the model conditions on Hugging Face and authenticate through `HF_TOKEN` or `huggingface-cli login`. Never store a token in this skill.

After setup, inference is offline by default.

## Prepare a reusable voice

Prepare both engine formats from a clean 6–30 second voice reference:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\prepare-voice.ps1" -Reference "C:\audio\authorized_voice.wav" -OutputDirectory "C:\audio\voices" -Name "authorized-voice" -Engine all -ConfirmVoiceRights
```

This creates `authorized-voice.pocket.safetensors` and `authorized-voice.chatterbox.pt`.

Load only Chatterbox `.pt` states created locally or obtained from a trusted source.

Prepare one engine directly when needed:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine pocket --prepare-voice --reference "C:\audio\authorized_voice.wav" --voice-state "C:\audio\authorized_voice_pocket.safetensors" --confirm-voice-rights

& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine chatterbox --prepare-voice --reference "C:\audio\authorized_voice.wav" --voice-state "C:\audio\authorized_voice_chatterbox.pt" --confirm-voice-rights
```

If `--voice-state` is omitted during preparation, save beside the reference with an engine-specific suffix.

## Synthesize

Write natural spoken English. Remove Markdown, raw URLs, code fences, tables, and citation syntax.

Pocket, the fast default:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --text "Your spoken answer." --voice-state "C:\audio\authorized_voice_pocket.safetensors" --output "C:\output\reply.wav"
```

Chatterbox Turbo:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --engine chatterbox --text "That was unexpected. [chuckle] Let us try again." --voice-state "C:\audio\authorized_voice_chatterbox.pt" --output "C:\output\reply.wav"
```

For one-off cloning, replace `--voice-state` with `--reference` and add `--confirm-voice-rights`.

For complex text, save UTF-8 text to a file and use `--text-file`. The helper splits long text at natural boundaries, keeps the model loaded, and joins all segments into one WAV or MP3.

## Expressive tags

Use these Chatterbox Turbo tags sparingly:

`[clear throat]`, `[sigh]`, `[shush]`, `[cough]`, `[groan]`, `[sniff]`, `[gasp]`, `[chuckle]`, `[laugh]`

Do not use tags with Pocket; it may pronounce them.

## Deliver

Verify the output exists and has non-zero duration with `ffprobe`, then return it as playable audio:

```markdown
![audio](C:\absolute\path\reply.wav)
```

Chatterbox output includes Resemble AI's built-in neural watermark.
