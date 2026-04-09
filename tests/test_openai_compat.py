import json
from unittest.mock import MagicMock, patch

from colab_tracker.ai.openai_compat import OpenAICompatProvider


def _mock_response(content, prompt_tokens=100, completion_tokens=50):
    """Create a mock OpenAI ChatCompletion response."""
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    resp.usage.prompt_tokens = prompt_tokens
    resp.usage.completion_tokens = completion_tokens
    return resp


class TestOpenAICompatProvider:
    def setup_method(self):
        self.mock_get_secret = patch(
            "colab_tracker.ai.openai_compat.get_secret", return_value="fake_key"
        )
        self.mock_get_secret.start()

    def teardown_method(self):
        self.mock_get_secret.stop()

    def test_is_available_with_key(self):
        provider = OpenAICompatProvider("groq")
        assert provider.is_available() is True

    def test_is_available_without_key(self):
        with patch("colab_tracker.ai.openai_compat.get_secret", return_value=None):
            provider = OpenAICompatProvider("groq")
            assert provider.is_available() is False

    def test_name_returns_provider_name(self):
        provider = OpenAICompatProvider("groq")
        assert provider.name == "Groq"

    def test_diagnose_returns_result_on_valid_response(self):
        provider = OpenAICompatProvider("groq")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_response(
            json.dumps({
                "fixed_code": "print('hello')",
                "explanation": "Fixed print statement",
                "confidence": "high",
            })
        )
        provider._client = mock_client

        result = provider.diagnose(
            cell_source="print('hello'",
            traceback_text="SyntaxError: EOL",
            context={"error_type": "SyntaxError", "error_message": "EOL"},
        )

        assert result is not None
        assert result.fixed_code == "print('hello')"
        assert result.confidence == "high"
        assert result.provider_name == "groq"
        assert result.input_tokens == 100
        assert result.output_tokens == 50

    def test_diagnose_returns_none_on_empty_response(self):
        provider = OpenAICompatProvider("groq")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_response("")
        provider._client = mock_client

        result = provider.diagnose("x", "error", {})
        assert result is None

    def test_diagnose_returns_none_on_invalid_json(self):
        provider = OpenAICompatProvider("groq")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_response(
            "This is not JSON"
        )
        provider._client = mock_client

        result = provider.diagnose("x", "error", {})
        assert result is None

    def test_diagnose_returns_none_on_exception(self):
        provider = OpenAICompatProvider("groq")
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("API error")
        provider._client = mock_client

        result = provider.diagnose("x", "error", {})
        assert result is None

    def test_cost_tracked_for_paid_provider(self):
        provider = OpenAICompatProvider("openai")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_response(
            json.dumps({
                "fixed_code": "x=1",
                "explanation": "fix",
                "confidence": "high",
            }),
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
        )
        provider._client = mock_client

        result = provider.diagnose("x", "err", {})
        assert result is not None
        assert result.cost_usd > 0

    def test_cost_zero_for_free_provider(self):
        provider = OpenAICompatProvider("groq")
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = _mock_response(
            json.dumps({
                "fixed_code": "x=1",
                "explanation": "fix",
                "confidence": "high",
            })
        )
        provider._client = mock_client

        result = provider.diagnose("x", "err", {})
        assert result is not None
        assert result.cost_usd == 0.0
