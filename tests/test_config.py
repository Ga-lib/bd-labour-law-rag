import pytest

from rag.config import Settings


def test_defaults_load_without_env(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    s = Settings(_env_file=None)
    assert s.top_k == 5
    assert s.collection_name == "bd_labour_law"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("TOP_K", "8")
    assert Settings(_env_file=None).top_k == 8


def test_secret_is_masked(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_supersecret")
    s = Settings(_env_file=None)
    assert "gsk_supersecret" not in repr(s)
    assert s.require_groq_key() == "gsk_supersecret"


def test_missing_key_fails_clearly(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        Settings(_env_file=None).require_groq_key()


def test_top_k_is_validated(monkeypatch):
    monkeypatch.setenv("TOP_K", "0")
    with pytest.raises(ValueError):
        Settings(_env_file=None)
