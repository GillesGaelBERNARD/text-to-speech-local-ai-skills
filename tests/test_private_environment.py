from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "skills" / "local-voice-tts" / "scripts" / "private_environment.py"
SPEC = importlib.util.spec_from_file_location("local_voice_private_environment", SCRIPT)
assert SPEC and SPEC.loader
private_environment = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = private_environment
SPEC.loader.exec_module(private_environment)


def test_inference_subprocess_environment_drops_credentials():
    source = {
        "PATH": "tools",
        "HF_TOKEN": "x",
        "GITHUB_TOKEN": "x",
        "OPENAI_API_KEY": "x",
        "AWS_SECRET_ACCESS_KEY": "x",
        "SERVICE_PASSWORD": "x",
        "TOKENIZERS_PARALLELISM": "false",
    }
    sanitized = private_environment.sanitized_environment(source)
    assert sanitized == {
        "PATH": "tools",
        "TOKENIZERS_PARALLELISM": "false",
    }
