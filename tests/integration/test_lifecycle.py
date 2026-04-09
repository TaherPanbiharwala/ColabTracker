"""
Lifecycle integration tests: start() / stop() / settings forwarding.

The most important regression here is "settings actually get forwarded".
ColabTrackerSettings has model_config = ConfigDict(extra="ignore"), so any
field passed to start() that isn't an explicit class field is silently
dropped — that's how the Phase 2 settings bug shipped. We assert each
Phase 2 field round-trips through start() unchanged.
"""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import patch

import pytest


@pytest.fixture
def patched_environment(
    fake_get_secret,
    fake_nvidia_smi,
    fake_colab,
    fake_ipython,
    fake_telegram,
):
    """Patch every external boundary so colab_tracker.start() succeeds."""
    with (
        patch("colab_tracker.core.monitor.get_ipython", return_value=fake_ipython),
        patch("colab_tracker.core.monitor.TelegramBot.start"),
        patch("colab_tracker.core.monitor.TelegramBot.stop"),
    ):
        yield {"ipython": fake_ipython, "telegram": fake_telegram}


def _swap_notifier(instance, fake_telegram):
    """Replace every notifier reference on a live monitor with FakeTelegram."""
    instance.notifier = fake_telegram
    instance.training_tracker.notifier = fake_telegram
    instance.bot.notifier = fake_telegram
    instance.bot.handlers.notifier = fake_telegram


class TestStart:
    def test_creates_singleton(self, patched_environment, fake_telegram):
        import colab_tracker

        assert colab_tracker._tracker_instance is None
        colab_tracker.start(auto_disconnect=False)
        assert colab_tracker._tracker_instance is not None
        _swap_notifier(colab_tracker._tracker_instance, fake_telegram)

    def test_registers_ipython_hooks(self, patched_environment, fake_telegram):
        import colab_tracker

        ip = patched_environment["ipython"]
        colab_tracker.start(auto_disconnect=False)
        # pre_run_cell + post_run_cell registered, set_custom_exc called
        assert "pre_run_cell" in ip._handlers
        assert "post_run_cell" in ip._handlers
        assert ip._exc_handler is not None
        _swap_notifier(colab_tracker._tracker_instance, fake_telegram)

    def test_wires_handlers_monitor_reference(
        self, patched_environment, fake_telegram
    ):
        """Regression: handlers._monitor must be set so /metrics, /chart work."""
        import colab_tracker

        colab_tracker.start(auto_disconnect=False)
        instance = colab_tracker._tracker_instance
        assert instance.bot.handlers._monitor is instance
        _swap_notifier(instance, fake_telegram)

    def test_double_start_is_noop(self, patched_environment, fake_telegram, capsys):
        import colab_tracker

        colab_tracker.start(auto_disconnect=False)
        first_instance = colab_tracker._tracker_instance
        _swap_notifier(first_instance, fake_telegram)

        colab_tracker.start(auto_disconnect=False)
        # Same singleton — no replacement, no crash
        assert colab_tracker._tracker_instance is first_instance
        captured = capsys.readouterr()
        assert "Already running" in captured.out


class TestSettingsForwarding:
    """
    Regression for the Phase 2 bug: ColabTrackerSettings has extra="ignore",
    so any field that isn't explicitly declared on the class is silently
    dropped. start() must pass every Phase 2 kwarg through.
    """

    def test_metrics_interval_forwarded(self, patched_environment, fake_telegram):
        import colab_tracker

        colab_tracker.start(auto_disconnect=False, metrics_interval=7)
        instance = colab_tracker._tracker_instance
        assert instance.settings.metrics_interval == 7
        _swap_notifier(instance, fake_telegram)

    def test_metrics_time_interval_forwarded(
        self, patched_environment, fake_telegram
    ):
        import colab_tracker

        colab_tracker.start(auto_disconnect=False, metrics_time_interval=3)
        instance = colab_tracker._tracker_instance
        assert instance.settings.metrics_time_interval == 3
        _swap_notifier(instance, fake_telegram)

    def test_anomaly_detection_disabled_disables_detector(
        self, patched_environment, fake_telegram
    ):
        import colab_tracker

        colab_tracker.start(auto_disconnect=False, anomaly_detection=False)
        instance = colab_tracker._tracker_instance
        assert instance.settings.anomaly_detection is False
        # When disabled, the detector is not attached to the tracker
        assert instance.training_tracker.anomaly_detector is None
        _swap_notifier(instance, fake_telegram)

    def test_drive_folder_forwarded(self, patched_environment, fake_telegram):
        import colab_tracker

        colab_tracker.start(auto_disconnect=False, drive_folder="MyResults")
        instance = colab_tracker._tracker_instance
        assert instance.settings.drive_folder == "MyResults"
        _swap_notifier(instance, fake_telegram)

    def test_auto_stop_on_critical_forwarded(
        self, patched_environment, fake_telegram
    ):
        import colab_tracker

        colab_tracker.start(auto_disconnect=False, auto_stop_on_critical=True)
        instance = colab_tracker._tracker_instance
        assert instance.settings.auto_stop_on_critical is True
        _swap_notifier(instance, fake_telegram)


class TestStop:
    def test_clears_singleton(self, patched_environment, fake_telegram):
        import colab_tracker

        colab_tracker.start(auto_disconnect=False)
        _swap_notifier(colab_tracker._tracker_instance, fake_telegram)
        colab_tracker.stop()
        assert colab_tracker._tracker_instance is None

    def test_unregisters_hooks(self, patched_environment, fake_telegram):
        import colab_tracker

        ip = patched_environment["ipython"]
        colab_tracker.start(auto_disconnect=False)
        _swap_notifier(colab_tracker._tracker_instance, fake_telegram)
        colab_tracker.stop()
        # both event lists should be empty after deactivation
        assert ip._handlers.get("pre_run_cell", []) == []
        assert ip._handlers.get("post_run_cell", []) == []

    def test_clears_patches_applied(self, patched_environment, fake_telegram):
        import colab_tracker
        from colab_tracker import frameworks as fw

        colab_tracker.start(auto_disconnect=False)
        _swap_notifier(colab_tracker._tracker_instance, fake_telegram)
        # Inject a fake patch entry to verify it gets cleared
        fw._patches_applied["fake.patch"] = lambda: None
        colab_tracker.stop()
        assert fw._patches_applied == {}


class TestStartupNotification:
    def test_sends_startup_message(self, patched_environment, fake_telegram):
        """The startup message goes through the original notifier, not the swap.
        We verify by patching at construction time via the monitor fixture style."""
        import colab_tracker

        # Pre-swap the httpx client so the startup message is captured.
        with patch(
            "colab_tracker.notifications.notify.httpx.Client"
        ) as mock_client:
            from unittest.mock import MagicMock

            instance = MagicMock()
            instance.post.return_value = MagicMock(status_code=200)
            mock_client.return_value = instance

            colab_tracker.start(auto_disconnect=False)
            # at least one POST happened (the startup notification)
            assert instance.post.call_count >= 1


class TestSettingsDefaults:
    """Regression: idle_timeout default must stay at 1800s (30 min).

    A 60s default caused phase2 e2e to fire 'Notebook finished' mid-run while
    the user was still interacting with the notebook. 1800s is the deliberate
    ceiling — see project memory `project_colab_idle_constraint`.
    """

    def test_idle_timeout_default_is_1800(self):
        from colab_tracker.config.settings import ColabTrackerSettings

        s = ColabTrackerSettings()
        assert s.idle_timeout == 1800

    def test_idle_timeout_upper_bound_allows_24h(self):
        from colab_tracker.config.settings import ColabTrackerSettings

        # 86400 must be acceptable for unattended long runs
        s = ColabTrackerSettings(idle_timeout=86400)
        assert s.idle_timeout == 86400


class TestLazyFrameworkInstall:
    """Regression: framework hooks must install lazily when the user imports
    their ML library in a PRIOR cell and then calls fit() in the next cell.

    Previously we patched builtins.__import__ to install hooks on every
    import — that fired during tensorflow's own nested init chain and racing
    with half-initialized Keras classes produced:
        AttributeError: module 'keras.src.backend' has no attribute 'numpy'
    We reverted that and now re-run install_hooks() at each pre_run_cell
    boundary instead, where prior imports have fully settled.
    """

    def test_keras_visible_at_cell_start_gets_hooked(
        self, patched_environment, fake_telegram
    ):
        import colab_tracker
        from colab_tracker import frameworks as fw

        ip = patched_environment["ipython"]
        colab_tracker.start(auto_disconnect=False)
        instance = colab_tracker._tracker_instance
        _swap_notifier(instance, fake_telegram)

        # Sanity: nothing hooked yet (no ML modules in sys.modules at start)
        assert instance._hooked_framework is None
        assert "keras.Model.fit" not in fw._patches_applied

        # Build a minimal fake `keras` module that satisfies install_keras_hook:
        #   keras.Model.fit              — the attribute we patch
        #   keras.callbacks.Callback     — base class for the injected callback
        class _FakeCallback:
            def __init__(self):
                pass

        fake_callbacks = ModuleType("keras.callbacks")
        fake_callbacks.Callback = _FakeCallback

        def _original_fit(self, *a, **kw):
            return "ORIGINAL"

        class _FakeModel:
            pass

        _FakeModel.fit = _original_fit

        fake_keras = ModuleType("keras")
        fake_keras.Model = _FakeModel
        fake_keras.callbacks = fake_callbacks

        # Stash any pre-existing keras module so we can restore on teardown
        prior_keras = sys.modules.get("keras")
        prior_callbacks = sys.modules.get("keras.callbacks")
        sys.modules["keras"] = fake_keras
        sys.modules["keras.callbacks"] = fake_callbacks
        try:
            # Simulate IPython firing pre_run_cell for the NEXT user cell.
            # With keras now in sys.modules, _on_cell_start's lazy install
            # should detect keras and patch Model.fit.
            ip.fire_pre_run_cell("model.fit(x, y)")

            assert instance._hooked_framework == "keras"
            assert "keras.Model.fit" in fw._patches_applied
            # The original fit was captured for restore
            assert fw._patches_applied["keras.Model.fit"] is _original_fit
            # And keras.Model.fit now points at the patched wrapper
            assert _FakeModel.fit is not _original_fit
        finally:
            # Restore sys.modules
            if prior_keras is None:
                sys.modules.pop("keras", None)
            else:
                sys.modules["keras"] = prior_keras
            if prior_callbacks is None:
                sys.modules.pop("keras.callbacks", None)
            else:
                sys.modules["keras.callbacks"] = prior_callbacks

    def test_no_framework_does_not_spam_logs(
        self, patched_environment, fake_telegram, caplog
    ):
        """Regression: install_hooks() on the no-framework path must be
        silent. A DEBUG line in the hot path caused hundreds of identical
        log lines to flood the notebook during tensorflow init."""
        import logging

        import colab_tracker

        ip = patched_environment["ipython"]
        colab_tracker.start(auto_disconnect=False, debug=True)
        instance = colab_tracker._tracker_instance
        _swap_notifier(instance, fake_telegram)

        # Fire 10 cell-start events with no framework loaded. None of them
        # should emit a "No ML framework detected" debug line.
        with caplog.at_level(logging.DEBUG, logger="colab_tracker"):
            for _ in range(10):
                ip.fire_pre_run_cell("print('noop')")

        matching = [r for r in caplog.records if "No ML framework detected" in r.message]
        assert matching == [], (
            f"Expected zero 'No ML framework detected' logs, got {len(matching)}"
        )
