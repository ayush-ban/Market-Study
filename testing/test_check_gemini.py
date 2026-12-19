"""Tests for the Gemini check that need no internet. Run with:  python -m pytest"""

from pipeline.check_gemini import get_key, main


def test_missing_key_gives_plain_message(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    code = main([], env_file=tmp_path / ".env")          # file does not exist
    assert code == 2
    assert "No GEMINI_API_KEY found" in capsys.readouterr().err


def test_key_is_read_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=abc123\n", encoding="utf-8")
    assert get_key(env) == "abc123"


def test_empty_key_counts_as_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    assert get_key(env) is None