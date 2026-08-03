# Emily evaluation and three-pair benchmark

> [!NOTE]
> All voice/reference audio in this directory is built from CC0/public-domain sources. See [`reference/SOURCES.md`](reference/SOURCES.md) for layer-by-layer provenance. The synthetic files are voice imitations, not authentic recordings of the source speaker.

This pack compares both optimized engines against their prior implementations. Pocket uses the same production configuration validated in the Karlach skill, with only the authorized voice reference changed to this repository's CC0 Emily asset. Chatterbox remains unchanged by the Pocket work.

SHA-256 hashes for curated audio are recorded in [`SHA256SUMS.txt`](SHA256SUMS.txt).

## Reference audio

| File | Description |
|---|---|
| [Noisy source](reference/emily_source_campfire_guitar.mp3) | ~15 s CC0 speech + campfire + guitar mix |
| [Isolated vocals MP3](reference/emily_isolated_vocals.mp3) | Hybrid Demucs estimate used for evaluation |
| [Isolated vocals WAV](reference/emily_isolated_vocals.wav) | Lossless input used to prepare engine voice states |

The optimized skill includes a 161 KiB Chatterbox GGUF conditionals profile and a 353 KiB Pocket MP3 reference derived from this authorized CC0 audio. It does not bundle another person's proprietary voice material.

## Pocket: three isolated before/after pairs

Each cell below launches a fresh process, loads the model and Emily voice, generates the complete utterance, encodes the LAME V0 MP3, and exits before timing stops. No Pocket or Python inference process remains between tasks. Long-form sentence chunks stay inside the active task and share one model/reference cache.

Measured configuration: PocketTTS.cpp pinned at `e801e7d6`, Pocket TTS 2.1 assets, ONNX Runtime 1.23.2, INT8 graph set, 8 CPU threads, two flow steps, seed 593, Windows 11 on Ryzen 9 5900HS. The RTX 3050 Ti is unused.

| Case | Previous Python wall | Optimized native wall | Audio (previous / optimized) | Wall speedup | Optimized cold x | Peak RAM (previous / optimized) | Size (previous / optimized) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neutral | 11.405 s | **3.607 s** | 12.00 / 14.21 s | **3.16x** | **3.94x** | 865 / **305 MB** | 241,484 / **162,646 B** |
| Expressive | 13.079 s | **4.866 s** | 17.04 / 21.13 s | **2.69x** | **4.34x** | 889 / **316 MB** | 342,284 / **237,646 B** |
| Long | 22.811 s | **8.352 s** | 41.00 / 41.40 s | **2.73x** | **4.96x** | 884 / **320 MB** | 821,804 / **478,990 B** |
| **Total** | **47.296 s** | **16.825 s** | **70.04 / 76.74 s** | **2.81x** | **4.56x** | **889 / 320 MB** | **1,405,572 / 879,282 B** |

The optimized engine cuts full-delivery wall time by 64.4%, peak RAM by 64.0%, and delivered storage by 37.4%. Against the older timings already recorded in `benchmark-results.csv` (76.63 s total), the new native run is 4.55x faster. All outputs are finite, non-silent, and 0.0% clipped.

Cold neutral raw-PCM TTFA improved from 5.54 s to 0.98 s (5.7x). A warm first chunk can be much faster, but these figures intentionally include process/model startup and leave nothing resident afterward.

### Pocket pair 1: neutral identity

Same prompt: [`prompts/neutral.txt`](prompts/neutral.txt).

- [Fresh previous Python baseline](benchmarks/neutral_pocket_baseline_rerun.mp3) — 11.405 s wall / 12.00 s audio
- [Optimized native ONNX INT8](benchmarks/neutral_pocket_optimized.mp3) — 3.607 s wall / 14.21 s audio

### Pocket pair 2: expressive complexity

Pocket has no reaction-tag syntax, so both runs use expressive wording and punctuation: [`prompts/expressive_pocket.txt`](prompts/expressive_pocket.txt).

- [Fresh previous Python baseline](benchmarks/expressive_pocket_baseline_rerun.mp3) — 13.079 s wall / 17.04 s audio
- [Optimized native ONNX INT8](benchmarks/expressive_pocket_optimized.mp3) — 4.866 s wall / 21.13 s audio

### Pocket pair 3: long-form continuity

Same narration: [`prompts/long.txt`](prompts/long.txt).

- [Fresh previous Python baseline](benchmarks/long_pocket_baseline_rerun.mp3) — 22.811 s wall / 41.00 s audio
- [Optimized native ONNX INT8](benchmarks/long_pocket_optimized.mp3) — 8.352 s wall / 41.40 s audio

The ASR sanity check reports 7/207 word errors for the previous run and 9/207 for the optimized run. This small variance passed the same listening-led acceptance standard used for Karlach; listen to all three pairs for timbre, prosody, and continuity. Raw reports: [`pocket-baseline-rerun.json`](pocket-baseline-rerun.json), [`pocket-optimized-benchmark.json`](pocket-optimized-benchmark.json), [`pocket-ttfa.json`](pocket-ttfa.json), and [`pocket-quality-gate.json`](pocket-quality-gate.json).

## Chatterbox benchmark condition

- Windows 11
- AMD Ryzen 9 5900HS
- NVIDIA RTX 3050 Ti Laptop GPU, 4 GB VRAM
- 32 GB RAM
- optimized runtime: CrispASR 0.8.25, Chatterbox Turbo T3 Q8_0 + S3Gen Q8_0
- 24 kHz mono LAME V0 MP3 delivery
- seed 593
- each neutral/expressive/long Chatterbox run is a fresh OS process
- no persistent server or resident model between cases
- three consecutive idle GPU samples required before each task
- long input is passed once to one process, so internal sentence work shares one model load

Wall time starts immediately before process creation and ends after the complete MP3 exists and the process exits. `Cold x` is delivered audio duration divided by wall time; higher is better.

## Full comparison

| Case | Implementation | Wall | Audio | Cold x | Peak VRAM | GPU avg/max | CPU avg/max | Max power/temp | File |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Neutral | Previous PyTorch FP32 | 50.720 s | 12.94 s | 0.255× | — | — | — | — | 259,244 B |
| Neutral | **Optimized native Q8** | **8.710 s** | **12.32 s** | **1.414×** | **1,572 MB** | **40.4/86%** | **26.0/58.7%** | **24.32 W / 66 °C** | **138,203 B** |
| Expressive | Previous PyTorch FP32 | 69.390 s | 19.97 s | 0.288× | — | — | — | — | 399,884 B |
| Expressive | **Optimized native Q8** | **13.405 s** | **20.64 s** | **1.540×** | **1,584 MB** | **61.0/100%** | **25.7/53.0%** | **29.54 W / 68 °C** | **224,459 B** |
| Long | Previous PyTorch FP32 | 80.750 s | 39.29 s | 0.487× | — | — | — | — | 786,284 B |
| Long | **Optimized native Q8** | **24.645 s** | **42.36 s** | **1.719×** | **1,594 MB** | **52.0/95%** | **22.0/59.2%** | **28.28 W / 70 °C** | **468,011 B** |
| **Total** | Previous PyTorch FP32 | **200.860 s** | **72.20 s** | **0.359×** | — | — | — | — | **1,445,412 B** |
| **Total** | **Optimized native Q8** | **46.760 s** | **75.32 s** | **1.611×** | **1,594 MB** | — | — | — | **830,673 B** |

Across the three files, optimized full delivery is 4.30× faster by wall time and 42.5% smaller. It moves cold aggregate throughput from 0.359× to 1.611× real time. The GPU returned to its 9 MB desktop baseline and no Chatterbox/Crisp process remained after every optimized task.

A separate neutral raw-PCM run measured true cold time-to-first-audio at 2.560 seconds. It completed 12.41 seconds of stream audio in 8.532 seconds and also released back to 9 MB. This is much better than waiting for an atomic final MP3, but it confirms that sub-200 ms cold TTFA is not attainable for this model on this laptop.

Signal checks found finite samples, non-silent output, and 0.0% clipping in all three new files. Voice identity, tag realism, and continuity still require listening; quantization metrics alone cannot judge them.

## Chatterbox pair 1: neutral identity

Same 210-character prompt: [`prompts/neutral.txt`](prompts/neutral.txt).

- [Previous PyTorch Chatterbox](benchmarks/neutral_chatterbox.mp3) — 50.720 s wall / 12.94 s audio
- [Optimized native Q8 Chatterbox](benchmarks/neutral_chatterbox_optimized.mp3) — 8.710 s wall / 12.32 s audio
- [Pocket CPU reference](benchmarks/neutral_pocket.mp3) — 13.67 s wall / 12.05 s audio

## Chatterbox pair 2: expressive delivery

The Chatterbox prompt uses `[gasp]`, `[chuckle]`, and `[laugh]`: [`prompts/expressive_chatterbox.txt`](prompts/expressive_chatterbox.txt).

- [Previous PyTorch Chatterbox](benchmarks/expressive_chatterbox.mp3) — 69.390 s wall / 19.97 s audio
- [Optimized native Q8 Chatterbox](benchmarks/expressive_chatterbox_optimized.mp3) — 13.405 s wall / 20.64 s audio
- [Pocket CPU reference](benchmarks/expressive_pocket.mp3) — different untagged prompt; 22.91 s wall / 17.09 s audio

## Chatterbox pair 3: long-form continuity

Same 680-character narration: [`prompts/long.txt`](prompts/long.txt).

- [Previous PyTorch Chatterbox](benchmarks/long_chatterbox.mp3) — 80.750 s wall / 39.29 s audio
- [Optimized native Q8 Chatterbox](benchmarks/long_chatterbox_optimized.mp3) — 24.645 s wall / 42.36 s audio
- [Pocket CPU reference](benchmarks/long_pocket.mp3) — 40.05 s wall / 41.06 s audio

Listen for:

- similarity to the cleaned reference;
- accent and timbre stability;
- reaction-tag realism;
- pacing and pronunciation;
- discontinuities in the long case.

## Reproduce

Install the skill/models, then from the repository root:

```powershell
python -m pip install -r .\tools\requirements-benchmark.txt
python .\tools\benchmark_chatterbox.py
```

Raw optimized telemetry: [`optimized-benchmark.json`](optimized-benchmark.json). Compact table: [`benchmark-results.csv`](benchmark-results.csv).

Reproduce the optimized Pocket run after `setup.ps1 -Engine pocket`:

```powershell
python .\tools\benchmark_pocket.py `
  --backend optimized-native `
  --controller-python "$env:USERPROFILE\.codex\runtimes\local-voice-tts\pocket\.venv\Scripts\python.exe" `
  --output-dir .\examples\emily\benchmarks `
  --report .\examples\emily\pocket-optimized-benchmark.json
```

`benchmark_pocket.py` also accepts `--backend legacy-python` plus `--legacy-python` and `--voice-state` for a controlled rerun of the former implementation. `benchmark_pocket_ttfa.py` performs the cold streaming probe. Both tools refuse overlapping Pocket inference processes and create a fresh task process for every case.

## Rights

- Speech: CC0 interview excerpt (Internet Archive `AnInterviewWithEmilyLeche`)
- Campfire/guitar: CC0 FreeSound assets; exact links in [`reference/SOURCES.md`](reference/SOURCES.md)
- Synthetic outputs and GGUF conditionals: derived locally from that CC0 reference
- Do not present synthetic audio as a genuine recording of a real person
