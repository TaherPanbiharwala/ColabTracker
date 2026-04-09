from unittest.mock import patch

import pytest

from colab_tracker.ai.provider import (
    PROVIDERS,
    DiagnosisResult,
    create_provider,
    list_providers,
)


class TestCreateProvider:
    def test_groq_creates_openai_compat(self):
        with patch("colab_tracker.config.secrets.get_secret", return_value="fake_key"):
            provider = create_provider("groq")
            from colab_tracker.ai.openai_compat import OpenAICompatProvider

            assert isinstance(provider, OpenAICompatProvider)

    def test_anthropic_creates_anthropic_provider(self):
        with patch("colab_tracker.config.secrets.get_secret", return_value="fake_key"):
            provider = create_provider("anthropic")
            from colab_tracker.ai.anthropic_native import AnthropicProvider

            assert isinstance(provider, AnthropicProvider)

    def test_ollama_creates_ollama_provider(self):
        provider = create_provider("ollama")
        from colab_tracker.ai.ollama_local import OllamaProvider

        assert isinstance(provider, OllamaProvider)

    def test_auto_creates_auto_provider(self):
        with patch("colab_tracker.config.secrets.get_secret", return_value=None):
            provider = create_provider("auto")
            from colab_tracker.ai.fallback import AutoProvider

            assert isinstance(provider, AutoProvider)

    def test_invalid_raises_value_error(self):
        with pytest.raises(ValueError, match="Unknown provider"):
            create_provider("nonexistent_provider")

    def test_invalid_shows_available_list(self):
        with pytest.raises(ValueError, match="groq"):
            create_provider("nonexistent_provider")


class TestListProviders:
    def test_contains_free_section(self):
        result = list_providers()
        assert "Free" in result

    def test_contains_paid_section(self):
        result = list_providers()
        assert "Paid" in result

    def test_contains_auto(self):
        result = list_providers()
        assert "auto" in result

    def test_contains_all_provider_names(self):
        result = list_providers()
        for key in PROVIDERS:
            assert key in result


class TestDiagnosisResult:
    def test_cost_fields_default_zero(self):
        dr = DiagnosisResult(
            fixed_code="x=1",
            explanation="fix",
            confidence="high",
            provider_name="groq",
            model_used="llama-3.3-70b",
        )
        assert dr.cost_usd == 0.0
        assert dr.input_tokens == 0
        assert dr.output_tokens == 0

    def test_cost_fields_set(self):
        dr = DiagnosisResult(
            fixed_code="x=1",
            explanation="fix",
            confidence="high",
            provider_name="openai",
            model_used="gpt-4.1-mini",
            input_tokens=1000,
            output_tokens=500,
            cost_usd=0.0012,
        )
        assert dr.cost_usd == 0.0012
        assert dr.input_tokens == 1000
