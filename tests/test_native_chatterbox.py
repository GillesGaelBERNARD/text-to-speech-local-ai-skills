from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "skills" / "local-voice-tts" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location(
    "native_chatterbox", SCRIPT_DIR / "native_chatterbox.py"
)
assert SPEC and SPEC.loader
native = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = native
SPEC.loader.exec_module(native)


def test_q8_is_the_default_and_uses_explicit_companion_models(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCAL_VOICE_TTS_RUNTIME", str(tmp_path / "runtime"))
    monkeypatch.setenv("CRISPASR_CACHE_DIR", str(tmp_path / "models"))
    paths = native.NativePaths.resolve()
    assert paths.executable.parent == tmp_path / "runtime" / "crispasr"
    assert paths.t3_model.name == "chatterbox-turbo-t3-q8_0.gguf"
    assert paths.codec_model.name == "chatterbox-turbo-s3gen-q8_0.gguf"


def test_command_is_one_complete_task_and_has_no_project_specific_voice_name(tmp_path):
    paths = native.NativePaths(
        tmp_path / ("crispasr.exe" if os.name == "nt" else "crispasr"),
        tmp_path / "t3.gguf",
        tmp_path / "codec.gguf",
    )
    command = native.build_command(
        paths=paths,
        voice_pack=tmp_path / "authorized_voice.gguf",
        text="Hello. [laugh] Still one task.",
        seed=593,
        output=tmp_path / "reply.wav",
    )
    assert command.count("--tts") == 1
    assert "--tts-output" in command
    assert any(value.endswith("authorized_voice.gguf") for value in command)


def test_oom_detection_is_specific_to_allocation_failures():
    assert native.is_gpu_oom("CUDA failed to allocate 64 MiB: out of memory")
    assert not native.is_gpu_oom("invalid voice pack")


def test_cpu_and_decoder_fallback_flags_are_separate():
    cpu = native.environment_for_device("cpu")
    fallback = native.environment_for_device("auto", decoder_cpu=True)
    assert cpu["CRISPASR_CHATTERBOX_FULL_CPU"] == "1"
    assert "CRISPASR_CHATTERBOX_S3GEN_CPU" not in cpu
    assert fallback["CRISPASR_CHATTERBOX_S3GEN_CPU"] == "1"
