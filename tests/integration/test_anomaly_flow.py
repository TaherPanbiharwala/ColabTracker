"""
Anomaly detection integration: tracker.report() with bad metric →
AnomalyDetector → fake_telegram alert with the right buttons.
"""

from __future__ import annotations

from colab_tracker.core.tracker import TrainingMetrics


class TestNaNAlert:
    def test_nan_loss_sends_critical_alert(self, monitor, fake_telegram):
        # Need at least 2 history entries — anomaly check returns None for <2.
        monitor.training_tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        fake_telegram.reset()
        monitor.training_tracker.report(
            TrainingMetrics(epoch=2, loss=float("nan"))
        )
        # CRITICAL alert uses 🔴 emoji
        msg = fake_telegram.find_message("🔴")
        assert msg is not None
        assert "NaN" in msg["text"]

    def test_nan_alert_includes_stop_continue_buttons(
        self, monitor, fake_telegram
    ):
        monitor.training_tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        fake_telegram.reset()
        monitor.training_tracker.report(
            TrainingMetrics(epoch=2, loss=float("nan"))
        )
        msg = fake_telegram.find_message("🔴")
        assert msg is not None
        assert msg["reply_markup"] is not None
        button_texts = [
            b["text"]
            for row in msg["reply_markup"]["inline_keyboard"]
            for b in row
        ]
        assert any("Stop" in t for t in button_texts)
        assert any("Continue" in t for t in button_texts)


class TestSpikeAlert:
    def test_loss_spike_sends_warning(self, monitor, fake_telegram):
        # Build up a stable rolling window, then spike
        for i in range(1, 7):
            monitor.training_tracker.report(
                TrainingMetrics(epoch=i, loss=0.1)
            )
        fake_telegram.reset()
        monitor.training_tracker.report(
            TrainingMetrics(epoch=7, loss=10.0)  # 100× spike
        )
        msg = fake_telegram.find_message("⚠️")
        assert msg is not None
        assert "spike" in msg["text"].lower() or "spiked" in msg["text"].lower()


class TestDeduplication:
    def test_same_epoch_does_not_alert_twice(self, monitor, fake_telegram):
        # Inject NaN once
        monitor.training_tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        monitor.training_tracker.report(
            TrainingMetrics(epoch=2, loss=float("nan"))
        )
        first_count = sum(
            1 for m in fake_telegram.messages if "🔴" in m["text"]
        )
        # Now inject another NaN at the SAME epoch — should be deduped
        monitor.training_tracker.report(
            TrainingMetrics(epoch=2, loss=float("nan"))
        )
        second_count = sum(
            1 for m in fake_telegram.messages if "🔴" in m["text"]
        )
        assert second_count == first_count, (
            "duplicate alert sent for same epoch"
        )
