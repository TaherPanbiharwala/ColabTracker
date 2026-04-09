"""
Layer 3 integration test fixtures.

Builds on `tests/conftest.py` (which provides primitive boundary mocks) by
adding higher-level fixtures that wire a full ColabMonitor end-to-end with
all four external boundaries (Telegram, Colab, IPython, subprocess) mocked.
Tests get a ready-to-use monitor and a `fake_telegram` recorder.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Silence noisy upstream loggers — colab_tracker enables DEBUG when debug=True.
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)

# Pre-import matplotlib at module load so it lives in sys.modules BEFORE any
# `patch.dict(sys.modules, ...)` in fixtures runs. patch.dict snapshots the
# dict on entry and evicts any newly-added keys on exit — if matplotlib were
# first imported inside a patched window, it would be evicted on teardown,
# and matplotlib's C extensions raise ImportError on a second load attempt
# ("cannot load module more than once per process"). This makes /chart-related
# tests flaky depending on test order.
import matplotlib  # noqa: E402, I001

matplotlib.use("Agg")
import matplotlib.pyplot as _plt  # noqa: E402, F401, I001


# ──────────────────────────────────────────────────────────────────────────────
# Boundary recorders
# ──────────────────────────────────────────────────────────────────────────────


class FakeTelegram:
    """Records every send_message / send_photo call for assertions."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.photos: list[dict[str, Any]] = []

    def send_message(
        self,
        text: str,
        reply_markup: Any = None,
        silent: bool = False,
    ) -> bool:
        self.messages.append(
            {"text": text, "reply_markup": reply_markup, "silent": silent}
        )
        return True

    def send_photo(self, photo_bytes: bytes, caption: str = "") -> bool:
        self.photos.append({"bytes": photo_bytes, "caption": caption})
        return True

    def answer_callback(self, *_args: Any, **_kwargs: Any) -> bool:
        return True

    def close(self) -> None:
        pass

    # Test helpers ─────────────────────────────────────────────────────────────

    def find_message(self, substring: str) -> dict[str, Any] | None:
        for m in self.messages:
            if substring in m["text"]:
                return m
        return None

    def assert_sent(self, substring: str) -> dict[str, Any]:
        m = self.find_message(substring)
        assert m is not None, (
            f"Expected message containing {substring!r}, "
            f"got: {[msg['text'][:80] for msg in self.messages]}"
        )
        return m

    def reset(self) -> None:
        self.messages.clear()
        self.photos.clear()


class FakeIPython:
    """Records IPython hook registrations and can fire events synthetically."""

    def __init__(self) -> None:
        self.events = MagicMock()
        self.events.register = MagicMock(side_effect=self._register)
        self.events.unregister = MagicMock(side_effect=self._unregister)
        self.set_custom_exc = MagicMock(side_effect=self._set_exc)
        self._handlers: dict[str, list[Any]] = {}
        self._exc_handler: Any = None

    def _register(self, event: str, fn: Any) -> None:
        self._handlers.setdefault(event, []).append(fn)

    def _unregister(self, event: str, fn: Any) -> None:
        if event in self._handlers and fn in self._handlers[event]:
            self._handlers[event].remove(fn)

    def _set_exc(self, exc_tuple: Any, fn: Any) -> None:
        self._exc_handler = fn

    def fire_pre_run_cell(self, source: str = "print('hi')") -> None:
        info = MagicMock()
        info.raw_cell = source
        for fn in self._handlers.get("pre_run_cell", []):
            fn(info)

    def fire_post_run_cell(self, success: bool = True) -> None:
        result = MagicMock()
        result.success = success
        for fn in self._handlers.get("post_run_cell", []):
            fn(result)

    def fire_exception(self, etype: type, evalue: Exception) -> None:
        if self._exc_handler is None:
            raise RuntimeError("set_custom_exc was never called")
        shell = MagicMock()
        shell.showtraceback = MagicMock()
        self._exc_handler(shell, etype, evalue, None, None)


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def fake_telegram() -> FakeTelegram:
    return FakeTelegram()


@pytest.fixture
def fake_ipython() -> FakeIPython:
    return FakeIPython()


@pytest.fixture
def fake_get_secret():
    """Patches secret lookup to return known test credentials."""

    def _get(key: str) -> str | None:
        return {
            "TELEGRAM_BOT_TOKEN": "integration_test_token",
            "TELEGRAM_CHAT_ID": "integration_test_chat",
        }.get(key)

    with patch("colab_tracker.config.secrets.get_secret", side_effect=_get) as p:
        yield p


@pytest.fixture
def fake_nvidia_smi():
    """Patches subprocess.run so GPUMonitor returns deterministic stats."""
    result = MagicMock()
    result.returncode = 0
    result.stdout = "Tesla T4, 2048, 15360, 45"
    with patch("colab_tracker.core.gpu.subprocess.run", return_value=result):
        yield result


@pytest.fixture
def fake_colab():
    """Injects a fake google.colab namespace so secrets/runtime/drive don't fail."""
    fake_runtime = MagicMock()
    fake_drive = MagicMock()
    fake_userdata = MagicMock()
    fake_userdata.get = MagicMock(return_value=None)
    with patch.dict(
        "sys.modules",
        {
            "google": MagicMock(),
            "google.colab": MagicMock(),
            "google.colab.runtime": fake_runtime,
            "google.colab.drive": fake_drive,
            "google.colab.userdata": fake_userdata,
        },
    ):
        yield {
            "runtime": fake_runtime,
            "drive": fake_drive,
            "userdata": fake_userdata,
        }


@pytest.fixture(autouse=True)
def clean_singletons():
    """
    Reset module-level singletons between every integration test:
      - colab_tracker._tracker_instance
      - frameworks._patches_applied
    Without this, a test that calls start() leaks state into the next test.
    """
    import colab_tracker
    from colab_tracker import frameworks as fw

    yield

    # Teardown — try to deactivate cleanly first.
    if colab_tracker._tracker_instance is not None:
        with contextlib.suppress(Exception):
            colab_tracker._tracker_instance.deactivate()
        colab_tracker._tracker_instance = None
    fw._patches_applied.clear()


@pytest.fixture
def monitor(
    fake_telegram: FakeTelegram,
    fake_ipython: FakeIPython,
    fake_get_secret: Any,
    fake_nvidia_smi: Any,
    fake_colab: dict,
):
    """
    Build a fully-wired ColabMonitor for end-to-end integration tests.

    All four external boundaries are mocked:
      - IPython (via fake_ipython recorder, patched in monitor.get_ipython)
      - Telegram (notifier swapped for FakeTelegram, bot.start patched out)
      - Colab (sys.modules injection)
      - subprocess.run (fake nvidia-smi)

    The monitor's `notifier` and `bot.handlers.notifier` and
    `training_tracker.notifier` are all replaced with the same FakeTelegram,
    so any code path that sends Telegram messages is recorded uniformly.
    """
    from colab_tracker.config.settings import ColabTrackerSettings
    from colab_tracker.core.monitor import ColabMonitor

    with (
        patch("colab_tracker.core.monitor.get_ipython", return_value=fake_ipython),
        patch("colab_tracker.core.monitor.TelegramBot.start"),
        patch("colab_tracker.core.monitor.TelegramBot.stop"),
    ):
        settings = ColabTrackerSettings(
            auto_disconnect=False,
            metrics_interval=2,
            anomaly_detection=True,
            idle_timeout=600,  # don't trigger idle completion mid-test
        )
        m = ColabMonitor(settings)

        # Replace every notifier reference with FakeTelegram so messages are
        # recorded uniformly regardless of which subsystem sent them.
        m.notifier = fake_telegram
        m.training_tracker.notifier = fake_telegram
        m.bot.notifier = fake_telegram
        m.bot.handlers.notifier = fake_telegram

        m.activate()
        try:
            yield m
        finally:
            # Must deactivate explicitly: this monitor was constructed directly
            # (not via colab_tracker.start()), so colab_tracker._tracker_instance
            # stays None and the autouse `clean_singletons` teardown skips it.
            # Without this, activate()'s side effects — IPython hook
            # registrations, framework _patches_applied entries, the GPU
            # monitor thread — leak across tests.
            with contextlib.suppress(Exception):
                m.deactivate()


@pytest.fixture
def make_update():
    """
    Factory for fake telegram.Update objects used to drive command handlers.
    Returns a callable: make_update(chat_id="integration_test_chat", data=None).
    """

    def _make(chat_id: str = "integration_test_chat", data: str | None = None) -> Any:
        upd = MagicMock()
        upd.effective_chat.id = chat_id  # str — handlers compare via str()
        upd.message.reply_text = AsyncMock()
        query = MagicMock()
        query.answer = AsyncMock()
        query.edit_message_reply_markup = AsyncMock()
        query.data = data
        upd.callback_query = query
        return upd

    return _make
