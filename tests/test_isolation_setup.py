from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SETUP = ROOT / "skills" / "ai-vocal-isolation" / "scripts" / "setup.ps1"


def test_embedded_python_probe_uses_powershell_safe_quotes():
    script = SETUP.read_text(encoding="utf-8-sig")
    probe = script.split("& $runtimePython -c @'", 1)[1].split("'@", 1)[0]
    assert 'f"' not in probe
    assert "raise RuntimeError(f'Demucs checkpoint" in probe
