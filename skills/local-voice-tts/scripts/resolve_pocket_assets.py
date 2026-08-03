#!/usr/bin/env python3
"""Resolve pinned official Kyutai Pocket TTS export assets."""

from __future__ import annotations

import json

from huggingface_hub import hf_hub_download

MODEL_REVISION = "39592ff23c9ef80098bb74895d104c26275fe2c9"
VOCAB_REVISION = "d29db7978e464fb90cb3359ee0c69a273b9142cc"


def main() -> None:
    weights = hf_hub_download(
        repo_id="kyutai/pocket-tts",
        filename="languages/english/model.safetensors",
        revision=MODEL_REVISION,
    )
    tokenizer = hf_hub_download(
        repo_id="kyutai/pocket-tts-without-voice-cloning",
        filename="languages/english/tokenizer.model",
        revision=VOCAB_REVISION,
    )
    print(
        json.dumps(
            {
                "weights": weights,
                "tokenizer": tokenizer,
                "model_revision": MODEL_REVISION,
                "tokenizer_revision": VOCAB_REVISION,
            }
        )
    )


if __name__ == "__main__":
    main()
