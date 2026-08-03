# Model and engine setup

This guide targets the measured Windows 11 machine: Ryzen 9 5900HS, RTX 3050 Ti Laptop 4 GB (~60 W), and 32 GB RAM. Use native Chatterbox Turbo Q8_0 for expressive reaction tags and native Pocket ONNX INT8 for maximum delivery speed without GPU use. Downloads happen during setup; normal synthesis is local and offline.

## 1. Prerequisites

Install:

- Windows 10/11 and PowerShell;
- current NVIDIA laptop driver (CUDA 12-compatible; no separate CUDA Toolkit is required by the packaged runtime);
- Python 3.11 and 3.12, or `uv`;
- FFmpeg available as `ffmpeg.exe` on `PATH`;
- Git;
- CMake and Visual Studio 2022 C++ Build Tools for the Pocket native build.

`uv` is recommended because it resolves the two isolated Python environments quickly. Chatterbox inference itself is a native executable, not Python/PyTorch.

## 2. Install the skills

From the repository root:

```powershell
.\install-skills.ps1
```

Use `-Force` only when intentionally replacing the generic `local-voice-tts` and `ai-vocal-isolation` copies. The installer does not touch character-specific skills.

Restart Codex after installation.

## 3. Recommended Chatterbox setup

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" `
  -Engine chatterbox `
  -ChatterboxBackend auto `
  -ChatterboxQuant q8
```

This installs or reuses:

```text
%USERPROFILE%\.codex\runtimes\chatterbox-turbo\crispasr
%USERPROFILE%\.cache\crispasr\chatterbox-turbo-t3-q8_0.gguf
%USERPROFILE%\.cache\crispasr\chatterbox-turbo-s3gen-q8_0.gguf
```

The setup pins CrispASR 0.8.25 and verifies the release archive SHA-256 before extraction. The cache contains the 350M Chatterbox T3 model and S3Gen decoder. The skill includes only a 161 KiB CC0-derived Emily voice profile; it commits no upstream model weights.

`auto` selects the Windows CUDA runtime when `nvidia-smi` is present and otherwise installs a CPU binary. Explicit alternatives:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine chatterbox -ChatterboxBackend cuda
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine chatterbox -ChatterboxBackend cpu
```

## 4. Optimized Pocket setup

Pocket's voice-cloning weights are gated. Accept the conditions at `https://huggingface.co/kyutai/pocket-tts`, then authenticate locally with `huggingface-cli login` or expose `HF_TOKEN` only in the setup shell.

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine pocket
```

Setup checks out the pinned official PocketTTS.cpp source, applies the included Pocket 2.1 compatibility patch, resolves the official Kyutai weights, exports and validates the ONNX graphs, quantizes the supported graphs to INT8, and builds the native executable. Temporary PyTorch/export/build files are deleted after an atomic deployment.

The retained shared runtime is:

```text
%USERPROFILE%\.codex\runtimes\pocket-tts-native
```

It is shared by compatible skills, so the models are not duplicated. A tiny standard-library controller environment remains at `%USERPROFILE%\.codex\runtimes\local-voice-tts\pocket`. On the measured installation the executable, DLL, tokenizer, and model graph set occupy about 171 MiB; content-addressed voice/reference caches are additional. The setup-only export environment is removed.

The production configuration is fixed to ONNX Runtime INT8, 8 threads, two flow steps, and seed 593. It measured 4.56x aggregate cold real time, 320 MB peak process-tree RAM, and zero GPU VRAM across the three Emily tasks. Force a clean rebuild only when diagnosing or upgrading the pinned runtime:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine pocket -ForcePocketRebuild
```

The setup prepares the bundled CC0 Emily reference in the shared voice cache. Custom Pocket profiles are small `.pocket.json` pointers to content-addressed cached reference audio; old `.pocket.safetensors` files from the Python implementation are not loaded.

Run `-Engine all` to set up both inference engines.

## 5. Custom Chatterbox voices

The normal native runtime cannot extract Turbo conditionals directly from a WAV. Install the official Python model as a separate one-time baker:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" `
  -Engine chatterbox `
  -InstallVoiceBaker
```

The baker lives under `%USERPROFILE%\.codex\runtimes\chatterbox-turbo\voice-baker`. If a compatible official Chatterbox environment already exists at the shared runtime root, the helper reuses it instead of duplicating several gigabytes.

Prepare a clean authorized 6–30 second recording:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\prepare-voice.ps1" `
  -Reference "C:\audio\source_isolated.wav" `
  -OutputDirectory "C:\audio\voices" `
  -Name "my-authorized-voice" `
  -Engine chatterbox `
  -ConfirmVoiceRights
```

The baker loads official Chatterbox Turbo once, extracts the reference conditionals, converts them to a ~160 KiB GGUF voice profile, and exits. Later synthesis never loads PyTorch.

One-off `--reference` synthesis uses a SHA-256 content-addressed profile under `%USERPROFILE%\.codex\runtimes\chatterbox-turbo\voices`, so the same reference is not baked twice.

## 6. Generate and verify offline

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" `
  --check

& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" `
  --text "Offline synthesis is ready. [chuckle]" `
  --voice-state "C:\audio\voices\my-authorized-voice.chatterbox.gguf" `
  --output "C:\audio\reply.mp3"

ffprobe -v error -show_entries format=duration,size:format_tags `
  -of json "C:\audio\reply.mp3"
```

For a single request, one process loads the model, renders the entire supplied text, writes the final asset, exits, and releases GPU memory. There is no daemon or hidden warm process.

For a finite multi-utterance batch, `--batch-file` starts one loopback-only temporary server, reuses the model across items, and stops it in `finally` cleanup.

## 7. Quantization and memory controls

### Q8_0 — recommended

Q8 measured 1,572–1,594 MB peak driver VRAM across the three Emily cases. It was faster than Q4 in prior hardware trials and preserved voice/tags better. Use it unless another GPU workload leaves very little free memory.

### Q4_K — memory fallback

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\setup.ps1" -Engine chatterbox -ChatterboxQuant q4

& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --quant q4 --text "Lower-memory synthesis."
```

Q4 previously measured about 1.4 GB peak VRAM, but it was not faster and can alter voice/detail. Both T3 and S3Gen must use the matching quantization pair.

### OOM handling

On a CUDA allocation failure, the helper retries once with S3Gen/decoder on CPU while keeping T3 on GPU. For a deliberate full-CPU run:

```powershell
& "$env:USERPROFILE\.codex\skills\local-voice-tts\scripts\speak.ps1" --device cpu --text "CPU fallback."
```

Close games, browsers using GPU acceleration, image generators, and other CUDA workloads before latency-sensitive synthesis. The native runtime manages its own ~200 MiB T3 KV cache; there is no user-facing LLM-style layer-offload count to tune.

## 8. Output storage and provenance

- `.mp3`: LAME V0, 24 kHz mono, explicit `AI_GENERATED`, generator, notice, and comment metadata. Best default for storage and compatibility.
- `.wav`: PCM16, lossless, larger, and preferred for editing or downstream watermark/provenance inspection.

On the measured corpus, LAME V0 was roughly 4.4× smaller than PCM. MP3 transcodes can weaken neural-watermark detection, so do not remove the explicit AI metadata or surrounding disclosure.

## 9. Backend decision

| Backend | Status on RTX 3050 Ti 4 GB | Decision |
|---|---|---|
| Native GGUF Q8 (CrispASR) | 1.611× aggregate cold real time, 1.594 GB peak VRAM | Production default |
| Native GGUF Q4_K | Lower VRAM, slightly slower/less faithful in trials | Emergency memory fallback |
| Official PyTorch FP32 | ~3.2 GB VRAM and high per-process import/load cost | Voice baking only |
| PyTorch FP16/compile | Model contains paths that do not become a reliable end-to-end half-precision/compiled pipeline; cold compile cost dominates | Not shipped |
| Official ONNX graph set | Useful experimental export, but fragmented execution/provider fallback did not beat the native complete pipeline here | Not production |
| ONNX Runtime TensorRT / TensorRT | Engine-build time, unsupported/fallback operators, and workspace pressure are poor fits for 4 GB | Not recommended |
| llama.cpp-style GPU layers | Chatterbox T3, S3Gen, conditionals, and audio decoding are not a normal text LLM | Not applicable |

The benchmark optimizes time to the final playable asset, not an isolated model kernel. Native startup, generation, WAV handoff, and MP3 encoding are all included.

The separate cold streaming probe measured 2.560 seconds to first PCM audio on this machine. A persistent warm server can avoid model reload, but it permanently occupies VRAM and still does not make sub-200 ms generation realistic for Chatterbox Turbo here.

### Pocket backend decision

| Backend | Measured/technical result | Decision |
|---|---|---|
| Python FP32 (`pocket-tts` 2.1) | 1.48x aggregate cold real time, 889 MB peak RAM, 5.54 s cold TTFA | Replaced |
| Python dynamic/Torch INT8 | Quantization coverage and dispatch overhead did not improve full delivery reliably | Not shipped |
| Native ONNX FP32 | Functional but slower/larger than the validated quantized graph set | Fallback research only |
| **PocketTTS.cpp + ONNX Runtime INT8** | **4.56x aggregate cold real time, 320 MB peak RAM, 0.98 s cold TTFA** | **Production Pocket engine** |
| CUDA / TensorRT | Pocket's supported fast path here is CPU; engine conversion and fallback complexity do not justify occupying the 4 GB GPU | Not shipped |
| GGUF / llama.cpp GPU layers | Pocket is not distributed as a llama.cpp-style text LLM | Not applicable |

Pocket's native process retains the model and reference/KV state across sentence chunks inside one task. Normal one-shot requests exit after the asset is delivered. `--batch-file` deliberately starts one loopback-only temporary server for the finite batch and tears it down in `finally` cleanup.

The true cold stream TTFA is 0.98 s, versus 5.54 s for the former Python path. Warm first-chunk generation was approximately 42 ms in the Karlach validation, but the default intermittent-use design does not leave a service consuming CPU/RAM between tasks.

## 10. Laptop power and thermal behavior

- Plug in AC power and select the OEM/Windows performance profile for latency tests.
- Keep the rear/bottom vents clear; a raised stand materially helps sustained clocks.
- Do not overclock VRAM on a 4 GB laptop GPU for TTS reliability.
- The measured optimized suite peaked near 29 W and 70 °C; investigate throttling if clocks fall or temperature rises materially above the machine's normal range.
- A persistent server avoids cold load but permanently occupies ~1.6 GB VRAM. The default one-shot design is preferable for intermittent real-world use.

## 11. Reproduce the benchmark

```powershell
python -m pip install -r .\tools\requirements-benchmark.txt
python .\tools\benchmark_chatterbox.py
```

The runner refuses to overlap TTS tasks, requires three idle GPU samples before each case, launches a new process per prompt, monitors CPU/GPU/VRAM/power/temperature, validates the audio signal, and requires process/GPU release before continuing.

## 12. Troubleshooting

- **Native runtime missing:** rerun `setup.ps1 -Engine chatterbox`.
- **Q4 files missing:** rerun setup with `-ChatterboxQuant q4` before using `--quant q4`.
- **Custom voice baker missing:** rerun setup with `-InstallVoiceBaker`.
- **Old `.pt` voice state rejected:** recreate it as `.gguf` with `prepare-voice.ps1`; `.pt` loading is deliberately removed from inference.
- **CUDA unavailable:** update the NVIDIA driver or use `-ChatterboxBackend cpu` / `--device cpu`.
- **GPU OOM:** close GPU-heavy apps, try `--quant q4`, or force CPU.
- **FFmpeg missing:** install FFmpeg and add its `bin` directory to `PATH`.
- **Pocket cloning unavailable:** accept its Hugging Face terms, authenticate, and rerun Pocket setup.
- **Legacy Pocket `.safetensors` rejected:** recreate the authorized voice with `prepare-voice.ps1`; the native profile ends in `.pocket.json`.
- **Pocket native build fails:** install CMake plus Visual Studio 2022 C++ Build Tools, then rerun with `-ForcePocketRebuild`.
