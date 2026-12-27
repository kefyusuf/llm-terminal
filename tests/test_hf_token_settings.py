"""Regression coverage for Hugging Face token environment aliases and SecretStr storage."""

from pydantic import SecretStr

from llm_model_explorer.config import Settings, resolved_hf_token


def test_hf_token_accepts_project_prefixed_env(monkeypatch):
    """The project-prefixed token remains the canonical configuration name."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("AIMODEL_HF_TOKEN", "project-token")

    settings = Settings(_env_file=None)
    assert isinstance(settings.hf_token, SecretStr)
    assert settings.hf_token.get_secret_value() == "project-token"
    assert resolved_hf_token(settings) == "project-token"


def test_hf_token_accepts_standard_hugging_face_env(monkeypatch):
    """The standard Hugging Face token name remains compatible with README usage."""
    monkeypatch.delenv("AIMODEL_HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN", "standard-token")

    assert resolved_hf_token(Settings(_env_file=None)) == "standard-token"


def test_project_prefixed_hf_token_takes_precedence(monkeypatch):
    """Prefer explicit project configuration when both token names are present."""
    monkeypatch.setenv("AIMODEL_HF_TOKEN", "project-token")
    monkeypatch.setenv("HF_TOKEN", "standard-token")

    assert resolved_hf_token(Settings(_env_file=None)) == "project-token"


def test_hf_token_is_masked_in_reprs_and_serialization(monkeypatch):
    monkeypatch.setenv("AIMODEL_HF_TOKEN", "super-secret-value")
    settings = Settings(_env_file=None)

    assert "super-secret-value" not in repr(settings.hf_token)
    assert "super-secret-value" not in repr(settings)
    assert "super-secret-value" not in settings.model_dump_json()


def test_resolved_hf_token_handles_plain_and_empty_values():
    class FakeSettings:
        hf_token = None

    assert resolved_hf_token(FakeSettings()) is None
    FakeSettings.hf_token = "plain-token"
    assert resolved_hf_token(FakeSettings()) == "plain-token"
    FakeSettings.hf_token = SecretStr("")
    assert resolved_hf_token(FakeSettings()) is None
