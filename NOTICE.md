# Notices

## Code

Original scripts, skill instructions, and repository documentation are licensed under the MIT License in `LICENSE`.

The project depends on separately distributed packages and model weights. Their own licenses and terms continue to apply. The repository does not redistribute those weights.

The optimized Chatterbox path downloads the pinned CrispASR 0.8.25 native runtime from its official GitHub release. CrispASR is MIT-licensed and ships its own `LICENSE` and `THIRD_PARTY_NOTICES.txt`; the setup script preserves those files beside the executable.

The optimized Pocket path builds pinned [PocketTTS.cpp](https://github.com/VolgaGerm/PocketTTS.cpp) source and uses ONNX Runtime. PocketTTS.cpp and the official [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts) package code are MIT-licensed; the separately downloaded model weights remain subject to Kyutai's published model terms. No Pocket model weights are committed here.

## `examples/emily/`

Curated listening and reproducibility samples for the dual-engine TTS + vocal-isolation pipeline.

| Layer | License |
|---|---|
| Source speech excerpt | CC0 1.0 (public domain dedication) |
| Campfire / guitar beds | CC0 1.0 |
| Demucs-isolated reference | Derived locally from the CC0 mix |
| Synthetic benchmark MP3s | Generated with Pocket TTS / Chatterbox from the isolated reference |
| `skills/local-voice-tts/assets/emily_chatterbox_voice.gguf` | Chatterbox Turbo conditionals derived locally from the CC0 isolated reference |
| `skills/local-voice-tts/assets/emily_pocket_reference.mp3` | Copy of the CC0-derived isolated reference used as Pocket's default voice |

Layer-by-layer provenance: [`examples/emily/reference/SOURCES.md`](examples/emily/reference/SOURCES.md).

Synthetic outputs are generated voice imitations conditioned on the reference, not an authentic recording of the speaker. Do not present them as a live performance.

The bundled GGUF contains reusable speaker/reference conditionals, not upstream Chatterbox model weights. The Pocket reference is the same CC0-derived Emily audio already documented in the evaluation pack. Their source and consent provenance identify the CC0 Emily material. Custom users must create their own profiles only from recordings they are lawfully authorized to clone.
