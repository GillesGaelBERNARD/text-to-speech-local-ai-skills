from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
SPEC = importlib.util.spec_from_file_location(
    "local_voice_benchmark_privacy", TOOLS / "benchmark_privacy.py"
)
assert SPEC and SPEC.loader
privacy = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = privacy
SPEC.loader.exec_module(privacy)


def test_report_text_replaces_repo_and_home_paths():
    repo = Path.home() / "Documents" / "local-voice"
    value = f"output={repo / 'out.mp3'} cache={Path.home() / '.cache' / 'model'}"
    scrubbed = privacy.scrub_local_text(value, repo)
    assert str(Path.home()) not in scrubbed
    assert "<repo>" in scrubbed
    assert "%USERPROFILE%" in scrubbed


def test_report_path_is_relative_inside_repo():
    path = ROOT / "examples" / "emily" / "prompts" / "neutral.txt"
    assert privacy.portable_path(path, ROOT) == "examples/emily/prompts/neutral.txt"


def test_benchmark_children_do_not_inherit_credentials():
    assert privacy.sanitized_environment(
        {
            "PATH": "tools",
            "HF_TOKEN": "x",
            "SERVICE_API_KEY": "x",
            "AWS_SECRET_ACCESS_KEY": "x",
            "TOKENIZERS_PARALLELISM": "false",
        }
    ) == {"PATH": "tools", "TOKENIZERS_PARALLELISM": "false"}


def test_committed_benchmark_reports_do_not_name_a_windows_user_profile():
    for path in (ROOT / "examples" / "emily").glob("*.json"):
        report = path.read_text(encoding="utf-8-sig").casefold()
        assert "c:\\\\users\\\\" not in report, path
        assert "c:/users/" not in report, path
