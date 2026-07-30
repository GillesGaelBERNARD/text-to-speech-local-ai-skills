# Emily evaluation pack

> [!NOTE]
> All audio in this directory is built from **CC0 / public-domain** sources only.
> See [`reference/SOURCES.md`](reference/SOURCES.md) for layer-by-layer provenance.
> The repository MIT license covers the scripts and docs; third-party model terms still apply to Pocket TTS and Chatterbox weights.

The generic skills do not depend on these files. They exist so a public clone can demonstrate isolation + dual-engine TTS end-to-end from free-to-reuse audio.

SHA-256 hashes for the curated audio files are recorded in [`SHA256SUMS.txt`](SHA256SUMS.txt).

## Source cleaning

| File | Description |
|---|---|
| [Noisy source (campfire + guitar)](reference/emily_source_campfire_guitar.mp3) | ~15 s CC0 mix: Emily Leche interview excerpt + loud campfire + campfire guitar |
| [Hybrid Demucs isolated vocals](reference/emily_isolated_vocals.mp3) | Locally separated speech used as the evaluation reference |
| [Isolated vocals (WAV)](reference/emily_isolated_vocals.wav) | Same stem as PCM for voice-state export |

The isolated result is an estimate. Demucs may leave faint ambience or thin shared frequencies.

### Reconstruct voice states

Reusable Pocket / Chatterbox states are generated locally (they are gitignored as `*.safetensors` / `*.pt`):

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\prepare-voice.ps1" `
  -Reference "$PWD\reference\emily_isolated_vocals.wav" `
  -OutputDirectory "$PWD\voices" `
  -Name "emily" `
  -Engine all `
  -ConfirmVoiceRights
```

## Benchmark environment

- AMD Ryzen 9 5900HS
- NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB VRAM
- Pocket TTS on CPU (`audio-ai` runtime)
- Chatterbox TTS / Turbo on CUDA (`chatterbox-turbo` runtime)
- 24 kHz mono listening encodes at 192 kbps MP3
- listening files loudness-matched near −24 LUFS after timing
- wall time includes a fresh model load for each output

## Pair 1: neutral voice identity

Same prompt for both engines:

- [Pocket TTS](benchmarks/neutral_pocket.mp3) — 13.67 s wall / 12.05 s audio
- [Chatterbox Turbo](benchmarks/neutral_chatterbox.mp3) — 50.72 s wall / 12.94 s audio

Prompt: [`prompts/neutral.txt`](prompts/neutral.txt)

## Pair 2: expressive delivery

Pocket uses wording and punctuation. Chatterbox uses `[gasp]`, `[chuckle]`, and `[laugh]`.

- [Pocket TTS](benchmarks/expressive_pocket.mp3) — 22.91 s wall / 17.09 s audio
- [Chatterbox Turbo](benchmarks/expressive_chatterbox.mp3) — 69.39 s wall / 19.97 s audio

Prompts:

- [`prompts/expressive_pocket.txt`](prompts/expressive_pocket.txt)
- [`prompts/expressive_chatterbox.txt`](prompts/expressive_chatterbox.txt)

## Pair 3: long-form continuity

Same prompt for both engines. Each helper invocation keeps its selected model loaded while rendering several chunks into one file.

- [Pocket TTS](benchmarks/long_pocket.mp3) — 40.05 s wall / 41.06 s audio
- [Chatterbox Turbo](benchmarks/long_chatterbox.mp3) — 80.75 s wall / 39.29 s audio

Prompt: [`prompts/long.txt`](prompts/long.txt)

## Interpretation

These files are a small machine-specific comparison, not a scientific evaluation. Listen primarily for:

- similarity to the cleaned reference;
- accent and timbre;
- pacing consistency;
- artifacts at chunk boundaries;
- reaction-tag realism;
- pronunciation stability over longer text.

Pocket is intended as the fast default. Chatterbox is the deliberate higher-fidelity and expressive option.

## Rights

- Speech: CC0 interview excerpt (Internet Archive `AnInterviewWithEmilyLeche`)
- Campfire / guitar beds: CC0 FreeSound assets (see `reference/SOURCES.md`)
- Synthetic benchmark outputs: generated voice imitations conditioned on the isolated reference; not authentic recordings of the interviewee
- Do not present synthetic audio as a genuine recording of a real person
