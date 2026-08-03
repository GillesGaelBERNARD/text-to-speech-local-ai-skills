from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = ROOT / "skills" / "local-voice-tts" / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location(
    "local_voice_pocket_native", SCRIPT_DIR / "pocket_native.py"
)
assert SPEC and SPEC.loader
pocket = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = pocket
SPEC.loader.exec_module(pocket)


def test_default_reference_is_bundled_cc0_emily_audio():
    assert pocket.DEFAULT_REFERENCE.name == "emily_pocket_reference.mp3"
    assert pocket.DEFAULT_REFERENCE.is_file()


def test_custom_reference_requires_rights_confirmation(tmp_path):
    reference = tmp_path / "authorized.wav"
    reference.write_bytes(b"audio")
    args = pocket.build_parser().parse_args(
        ["--text", "Hello", "--reference", str(reference)]
    )
    with pytest.raises(ValueError, match="lawful permission"):
        pocket.validate_args(args)


def test_prepared_pocket_profile_is_small_json_not_pytorch_state(tmp_path):
    reference = tmp_path / "authorized.wav"
    reference.write_bytes(b"audio")
    args = pocket.build_parser().parse_args(
        [
            "--prepare-voice",
            "--reference",
            str(reference),
            "--confirm-voice-rights",
        ]
    )
    assert pocket.profile_destination(args, reference) == (
        tmp_path / "authorized.pocket.json"
    )


def test_content_addressed_voice_names_avoid_same_stem_collision(tmp_path):
    first = tmp_path / "a" / "voice.wav"
    second = tmp_path / "b" / "voice.wav"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    assert pocket.voice_cache_name(first) != pocket.voice_cache_name(second)
    assert pocket.voice_cache_name(first) == pocket.voice_cache_name(first)


def test_native_command_pins_measured_quality_speed_settings(tmp_path):
    command = pocket.native_command(
        text="Hello.",
        voice="voice-deadbeef.wav",
        rendered_wav=tmp_path / "out.wav",
        threads=8,
        seed=593,
        temperature=0.7,
    )
    assert command[command.index("--precision") + 1] == "int8"
    assert command[command.index("--threads") + 1] == "8"
    assert command[command.index("--lsd-steps") + 1] == "2"
    assert command[command.index("--seed") + 1] == "593"


def test_pocket_supports_streaming_but_not_stream_plus_file(tmp_path):
    args = pocket.build_parser().parse_args(
        ["--text", "Hello", "--stream", "--output", str(tmp_path / "out.mp3")]
    )
    with pytest.raises(ValueError, match="stdout"):
        pocket.validate_args(args)


def test_jsonl_batch_has_safe_unique_names(tmp_path):
    batch = tmp_path / "batch.jsonl"
    batch.write_text(
        '{"name":"first line","text":"Hello."}\n{"text":"Second."}\n',
        encoding="utf-8",
    )
    assert pocket.resolve_batch(batch) == [
        {"name": "first_line", "text": "Hello."},
        {"name": "utterance_002", "text": "Second."},
    ]


def test_batch_rejects_colliding_output_names(tmp_path):
    batch = tmp_path / "batch.json"
    batch.write_text(
        '[{"name":"same","text":"One."},{"name":"SAME","text":"Two."}]',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeats output name"):
        pocket.resolve_batch(batch)


def test_powershell_router_changes_only_the_pocket_controller():
    wrapper = (SCRIPT_DIR / "speak.ps1").read_text(encoding="utf-8-sig")
    assert "'pocket_native.py'" in wrapper
    assert "'speak.py'" in wrapper
    assert "'chatterbox'" in wrapper


def test_native_batch_server_patch_enforces_loopback_only():
    patch = (SCRIPT_DIR / "pockettts-cpp-2.1.patch").read_text(encoding="utf-8-sig")
    assert "+        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);" in patch
    assert "+        addr.sin_addr.s_addr = INADDR_ANY;" not in patch
