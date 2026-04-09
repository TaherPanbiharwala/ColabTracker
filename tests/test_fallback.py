from unittest.mock import MagicMock, patch

from colab_tracker.ai.fallback import AutoProvider
from colab_tracker.ai.provider import DiagnosisResult


def _mock_p(name: str, available: bool = True, result=None, error=None):
    provider = MagicMock()
    provider.name = name
    provider.is_available.return_value = available
    if error:
        provider.diagnose.side_effect = error
    else:
        provider.diagnose.return_value = result
    return provider


def _diag(provider_name="groq"):
    return DiagnosisResult(
        fixed_code="x=1",
        explanation="fix",
        confidence="high",
        provider_name=provider_name,
        model_used="test",
    )


def _pad(providers, total=5):
    """Pad provider list to match CHAIN length."""
    while len(providers) < total:
        providers.append(_mock_p(f"pad{len(providers)}"))
    return providers


class TestAutoProvider:
    @patch("colab_tracker.ai.fallback.create_provider")
    def test_tries_providers_in_chain_order(self, mock_create):
        """First provider fails, second succeeds."""
        p1 = _mock_p("Groq", result=None)
        p2 = _mock_p("Gemini", result=_diag("gemini"))
        mock_create.side_effect = _pad([p1, p2])

        auto = AutoProvider()
        result = auto.diagnose("code", "error", {})

        assert result is not None
        assert result.provider_name == "gemini"
        assert auto._last_used == "Gemini"

    @patch("colab_tracker.ai.fallback.create_provider")
    def test_skips_rate_limited_provider(self, mock_create):
        p1 = _mock_p("Groq", error=Exception("429 rate limit"))
        p2 = _mock_p("Gemini", result=_diag("gemini"))
        mock_create.side_effect = _pad([p1, p2])

        auto = AutoProvider()
        result = auto.diagnose("code", "error", {})

        assert result is not None
        assert result.provider_name == "gemini"

    @patch("colab_tracker.ai.fallback.create_provider")
    def test_skips_auth_error(self, mock_create):
        p1 = _mock_p("Groq", error=Exception("401 auth key invalid"))
        p2 = _mock_p("Gemini", result=_diag("gemini"))
        mock_create.side_effect = _pad([p1, p2])

        auto = AutoProvider()
        result = auto.diagnose("code", "error", {})

        assert result is not None

    @patch("colab_tracker.ai.fallback.create_provider")
    def test_returns_none_when_all_fail(self, mock_create):
        providers = [_mock_p(f"p{i}", result=None) for i in range(5)]
        mock_create.side_effect = providers

        auto = AutoProvider()
        result = auto.diagnose("code", "error", {})

        assert result is None

    @patch("colab_tracker.ai.fallback.create_provider")
    def test_only_includes_available_providers(self, mock_create):
        p1 = _mock_p("Groq", available=False)
        p2 = _mock_p("Gemini", available=True, result=_diag())
        rest = [_mock_p(f"p{i}", available=False) for i in range(3)]
        mock_create.side_effect = [p1, p2] + rest

        auto = AutoProvider()
        assert len(auto._providers) == 1

    @patch("colab_tracker.ai.fallback.create_provider")
    def test_name_includes_last_used(self, mock_create):
        p1 = _mock_p("Groq", result=_diag("groq"))
        mock_create.side_effect = _pad([p1])

        auto = AutoProvider()
        assert auto.name == "Auto"
        auto.diagnose("code", "error", {})
        assert "Groq" in auto.name

    @patch("colab_tracker.ai.fallback.create_provider")
    def test_is_available_false_when_no_providers(self, mock_create):
        providers = [_mock_p(f"p{i}", available=False) for i in range(5)]
        mock_create.side_effect = providers

        auto = AutoProvider()
        assert auto.is_available() is False
