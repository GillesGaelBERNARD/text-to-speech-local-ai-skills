from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "skills" / "local-voice-tts" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location(
    "local_voice_speak", SCRIPT_DIR / "speak.py"
)
assert SPEC and SPEC.loader
speak = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = speak
SPEC.loader.exec_module(speak)


def test_chatterbox_works_without_a_user_voice_by_using_cc0_profile():
    args = speak.build_parser().parse_args(
        ["--engine", "chatterbox", "--text", "A generic local voice."]
    )
    speak.validate_args(args)
    voice = speak.resolve_voice_state(args)
    assert voice == speak.DEFAULT_CHATTERBOX_STATE
    assert voice.name == "emily_chatterbox_voice.gguf"
    assert voice.is_file()


def test_optimized_chatterbox_is_the_cli_default():
    args = speak.build_parser().parse_args(["--text", "Default engine."])
    assert args.engine == "chatterbox"


def test_reference_still_requires_explicit_rights_confirmation():
    args = speak.build_parser().parse_args(
        ["--engine", "chatterbox", "--text", "Hello", "--reference", "voice.wav"]
    )
    try:
        speak.validate_args(args)
    except ValueError as error:
        assert "lawful permission" in str(error)
    else:
        raise AssertionError("Reference cloning must require a rights confirmation.")


def test_reference_and_voice_pack_are_mutually_exclusive():
    args = speak.build_parser().parse_args(
        [
            "--text",
            "Hello",
            "--reference",
            "voice.wav",
            "--voice-state",
            "voice.gguf",
            "--confirm-voice-rights",
        ]
    )
    try:
        speak.validate_args(args)
    except ValueError as error:
        assert "either --reference or --voice-state" in str(error)
    else:
        raise AssertionError("Ambiguous voice inputs must be rejected.")


def test_native_backend_rejects_inoperative_pytorch_sampler_controls():
    args = speak.build_parser().parse_args(["--text", "Hello", "--temperature", "0.7"])
    try:
        speak.validate_args(args)
    except ValueError as error:
        assert "official PyTorch sampler controls" in str(error)
    else:
        raise AssertionError(
            "Native inference must not silently ignore sampler controls."
        )


def test_preparation_without_destination_never_targets_bundled_default(tmp_path):
    reference = tmp_path / "authorized.wav"
    args = speak.build_parser().parse_args(
        [
            "--engine",
            "chatterbox",
            "--prepare-voice",
            "--reference",
            str(reference),
            "--confirm-voice-rights",
        ]
    )
    assert speak.voice_state_destination(args, reference) == (
        tmp_path / "authorized_chatterbox_voice.gguf"
    )
    assert (
        speak.voice_state_destination(args, reference) != speak.DEFAULT_CHATTERBOX_STATE
    )


def test_chatterbox_defaults_to_compact_mp3(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = speak.build_parser().parse_args(
        ["--engine", "chatterbox", "--text", "Hello"]
    )
    assert speak.output_path(args).suffix == ".mp3"


def test_streaming_and_file_output_are_mutually_exclusive(tmp_path):
    args = speak.build_parser().parse_args(
        [
            "--engine",
            "chatterbox",
            "--text",
            "Hello",
            "--stream",
            "--output",
            str(tmp_path / "reply.wav"),
        ]
    )
    try:
        speak.validate_args(args)
    except ValueError as error:
        assert "stdout" in str(error)
    else:
        raise AssertionError("Raw streaming cannot also target an encoded file.")


def test_jsonl_batch_has_stable_storage_safe_names(tmp_path):
    batch = tmp_path / "batch.jsonl"
    batch.write_text(
        '{"name":"first line","text":"Hello."}\n{"text":"Second."}\n',
        encoding="utf-8",
    )
    args = speak.build_parser().parse_args(
        ["--engine", "chatterbox", "--batch-file", str(batch)]
    )
    speak.validate_args(args)
    assert speak.resolve_batch(args) == [
        {"name": "first_line", "text": "Hello."},
        {"name": "utterance_002", "text": "Second."},
    ]


def test_batch_rejects_names_that_would_overwrite_each_other(tmp_path):
    batch = tmp_path / "batch.jsonl"
    batch.write_text(
        '{"name":"same","text":"One."}\n{"name":"SAME","text":"Two."}\n',
        encoding="utf-8",
    )
    args = speak.build_parser().parse_args(
        ["--engine", "chatterbox", "--batch-file", str(batch)]
    )
    try:
        speak.resolve_batch(args)
    except ValueError as error:
        assert "repeats output name" in str(error)
    else:
        raise AssertionError("Batch names must not overwrite one another.")
