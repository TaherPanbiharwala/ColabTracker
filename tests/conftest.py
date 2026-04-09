from unittest.mock import MagicMock, patch

import pytest

from colab_tracker.config.settings import ColabTrackerSettings
from colab_tracker.core.state import SharedState


@pytest.fixture
def state() -> SharedState:
    return SharedState()


@pytest.fixture
def settings() -> ColabTrackerSettings:
    return ColabTrackerSettings(auto_disconnect=False)


@pytest.fixture
def mock_ipython():
    ip = MagicMock()
    ip.events = MagicMock()
    ip.events.register = MagicMock()
    ip.events.unregister = MagicMock()
    ip.set_custom_exc = MagicMock()
    with patch("colab_tracker.core.monitor.get_ipython", return_value=ip):
        yield ip


@pytest.fixture
def mock_telegram():
    with patch("colab_tracker.notifications.notify.httpx.Client") as mock_client:
        instance = MagicMock()
        instance.post.return_value = MagicMock(status_code=200)
        mock_client.return_value = instance
        yield instance


@pytest.fixture
def mock_gpu():
    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = "Tesla T4, 2048, 15360, 45"
    with patch("colab_tracker.core.gpu.subprocess.run", return_value=mock_result):
        yield


@pytest.fixture
def mock_colab_runtime():
    mock_runtime = MagicMock()
    with patch.dict(
        "sys.modules",
        {
            "google": MagicMock(),
            "google.colab": MagicMock(),
            "google.colab.runtime": mock_runtime,
        },
    ):
        yield mock_runtime


@pytest.fixture
def mock_colab_secrets():
    def fake_get(key: str):
        secrets = {
            "TELEGRAM_BOT_TOKEN": "test_token_123",
            "TELEGRAM_CHAT_ID": "test_chat_456",
        }
        return secrets.get(key)

    with patch("colab_tracker.config.secrets.get_secret") as mock_get_secret:
        mock_get_secret.side_effect = fake_get
        yield mock_get_secret


@pytest.fixture
def mock_bot_start():
    """Prevent the real Telegram bot thread from starting during tests."""
    with patch("colab_tracker.core.monitor.TelegramBot.start"):
        yield


@pytest.fixture
def mock_llm_provider():
    """Mock LLM provider that returns a predefined DiagnosisResult."""
    from colab_tracker.ai.provider import DiagnosisResult

    provider = MagicMock()
    provider.name = "MockProvider"
    provider.is_available.return_value = True
    provider.diagnose.return_value = DiagnosisResult(
        fixed_code="print('fixed')",
        explanation="Fixed the code",
        confidence="high",
        provider_name="mock",
        model_used="mock-model",
        input_tokens=100,
        output_tokens=50,
        cost_usd=0.0,
    )
    return provider
