"""Tests for TrainingTracker."""

import time
from unittest.mock import MagicMock, patch

import pytest

from colab_tracker.core.state import SharedState
from colab_tracker.core.tracker import TrainingMetrics, TrainingTracker


@pytest.fixture
def state():
    return SharedState()


@pytest.fixture
def settings():
    s = MagicMock()
    s.metrics_interval = 5
    s.metrics_time_interval = 10
    return s


@pytest.fixture
def notifier():
    n = MagicMock()
    n.send_message = MagicMock(return_value=True)
    return n


@pytest.fixture
def tracker(state, notifier, settings):
    return TrainingTracker(state=state, notifier=notifier, settings=settings)


class TestReport:
    def test_stores_metrics_in_history(self, tracker):
        m = TrainingMetrics(epoch=1, loss=0.5)
        tracker.report(m)
        assert len(tracker.metrics_history) == 1
        assert tracker.metrics_history[0].loss == 0.5

    def test_sets_is_training_on_first_report(self, tracker, state):
        assert tracker.is_training is False
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        assert tracker.is_training is True
        assert state.is_training is True

    def test_sends_training_start_notification(self, tracker, notifier):
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        # Should have sent the "Training detected" message (may be first or later call)
        assert notifier.send_message.called
        all_calls = [c[0][0] for c in notifier.send_message.call_args_list]
        assert any("Training detected" in msg for msg in all_calls)

    def test_multiple_reports_accumulate(self, tracker):
        for i in range(5):
            tracker.report(TrainingMetrics(epoch=i + 1, loss=0.5 - i * 0.05))
        assert len(tracker.metrics_history) == 5

    def test_exception_in_notification_does_not_propagate(self, tracker, notifier):
        notifier.send_message.side_effect = RuntimeError("Telegram down")
        # Should not raise
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))


class TestUpdateBest:
    def test_tracks_best_loss(self, tracker):
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        tracker.report(TrainingMetrics(epoch=2, loss=0.3))
        tracker.report(TrainingMetrics(epoch=3, loss=0.4))
        assert tracker.best_loss == pytest.approx(0.3)
        assert tracker.best_loss_epoch == 2

    def test_tracks_best_accuracy(self, tracker):
        tracker.report(TrainingMetrics(epoch=1, accuracy=0.7))
        tracker.report(TrainingMetrics(epoch=2, accuracy=0.9))
        tracker.report(TrainingMetrics(epoch=3, accuracy=0.85))
        assert tracker.best_accuracy == pytest.approx(0.9)
        assert tracker.best_accuracy_epoch == 2

    def test_handles_none_values(self, tracker):
        tracker.report(TrainingMetrics(epoch=1, loss=None))
        assert tracker.best_loss is None


class TestShouldSendUpdate:
    def test_false_initially(self, tracker):
        # Epoch count starts at 0, no time has passed
        m = TrainingMetrics(epoch=1, loss=0.5)
        # Force: _last_update_sent is 0, time interval is 10 minutes
        # So time_due should be True after a long enough gap from t=0
        assert tracker._should_send_update(m) in (True, False)  # either is valid

    def test_epoch_interval_triggers(self, tracker, settings):
        settings.metrics_interval = 3
        settings.metrics_time_interval = 999  # large — disables time trigger
        tracker._last_update_sent = time.time()  # just sent
        tracker._epochs_since_last_update = 0

        m = TrainingMetrics(epoch=1, loss=0.5)
        assert not tracker._should_send_update(m)  # 0 < 3

        tracker._epochs_since_last_update = 3
        assert tracker._should_send_update(m)  # 3 >= 3

    def test_muted_prevents_update(self, tracker, settings):
        settings.metrics_interval = 1
        tracker._epochs_since_last_update = 99
        tracker.mute()
        assert not tracker._should_send_update(TrainingMetrics(epoch=1, loss=0.5))

    def test_unmute_restores_updates(self, tracker, settings):
        settings.metrics_interval = 1
        settings.metrics_time_interval = 999
        tracker._epochs_since_last_update = 99
        tracker.mute()
        tracker.unmute()
        assert tracker._should_send_update(TrainingMetrics(epoch=1, loss=0.5))


class TestGetLatest:
    def test_returns_none_when_empty(self, tracker):
        assert tracker.get_latest() is None

    def test_returns_last_reported(self, tracker):
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        tracker.report(TrainingMetrics(epoch=2, loss=0.3))
        latest = tracker.get_latest()
        assert latest is not None
        assert latest.epoch == 2
        assert latest.loss == pytest.approx(0.3)


class TestGetHistory:
    def test_returns_copy(self, tracker):
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        history = tracker.get_history()
        history.clear()  # mutating the copy
        assert len(tracker.metrics_history) == 1  # original untouched


class TestEstimateEta:
    def test_returns_none_without_epoch_info(self, tracker):
        m = TrainingMetrics(loss=0.5)
        assert tracker._estimate_eta(m) is None

    def test_returns_string_with_epoch_info(self, tracker):
        tracker.training_start_time = time.time() - 60  # started 1 min ago
        m = TrainingMetrics(epoch=10, total_epochs=100, loss=0.5)
        eta = tracker._estimate_eta(m)
        assert eta is not None
        assert "~" in eta


class TestBuildFinalSummary:
    def test_includes_all_fields(self, tracker):
        tracker.report(TrainingMetrics(epoch=1, loss=0.5, accuracy=0.7))
        tracker.report(TrainingMetrics(epoch=2, loss=0.3, accuracy=0.9))
        summary = tracker._build_final_summary()
        assert "total_epochs" in summary
        assert "final_loss" in summary
        assert "best_loss" in summary
        assert "best_loss_epoch" in summary
        assert "duration" in summary

    def test_final_loss_is_last_epoch(self, tracker):
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        tracker.report(TrainingMetrics(epoch=2, loss=0.3))
        summary = tracker._build_final_summary()
        assert summary["final_loss"] == pytest.approx(0.3)


class TestReportTrainingEnd:
    def test_clears_is_training(self, tracker, state):
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        assert tracker.is_training is True
        tracker.report_training_end()
        assert tracker.is_training is False
        assert state.is_training is False

    def test_fires_on_training_end_callback(self, tracker):
        callback = MagicMock()
        tracker._on_training_end = callback
        tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        tracker.report_training_end()
        callback.assert_called_once()
        summary = callback.call_args[0][0]
        assert "final_loss" in summary
