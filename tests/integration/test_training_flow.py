"""
Training flow integration: tracker.report() → telegram message end-to-end.

Verifies rate limiting (10 reports with metrics_interval=2 → exactly 5
periodic updates, not 10), the training-detected message, the
training-complete callback wiring, and mute().
"""

from __future__ import annotations

from colab_tracker.core.tracker import TrainingMetrics


class TestTrainingDetected:
    def test_first_report_sends_training_detected(
        self, monitor, fake_telegram
    ):
        fake_telegram.reset()
        monitor.training_tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        msg = fake_telegram.find_message("Training detected")
        assert msg is not None

    def test_first_report_sets_is_training(self, monitor):
        assert monitor.training_tracker.is_training is False
        monitor.training_tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        assert monitor.training_tracker.is_training is True


class TestRateLimiting:
    def test_metrics_interval_2_yields_5_updates_for_10_reports(
        self, monitor, fake_telegram
    ):
        """metrics_interval=2 (set by the monitor fixture) means a periodic
        update fires every 2 reports → 10 reports → 5 updates."""
        fake_telegram.reset()
        for i in range(1, 11):
            monitor.training_tracker.report(
                TrainingMetrics(epoch=i, loss=1.0 / i)
            )
        # Find all "Training progress" / "Epoch" updates
        progress_msgs = [
            m for m in fake_telegram.messages if "Epoch" in m["text"]
        ]
        # The first message is "Training detected" (no Epoch text), so we
        # filter strictly by Epoch presence. Should be exactly 5.
        assert len(progress_msgs) == 5, (
            f"expected 5 periodic updates, got {len(progress_msgs)}: "
            f"{[m['text'][:60] for m in fake_telegram.messages]}"
        )

    def test_periodic_update_includes_keyboard(self, monitor, fake_telegram):
        fake_telegram.reset()
        monitor.training_tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        monitor.training_tracker.report(TrainingMetrics(epoch=2, loss=0.4))
        # The second report should trigger an update (interval=2)
        progress = [m for m in fake_telegram.messages if "Epoch" in m["text"]]
        assert len(progress) == 1
        kb = progress[0]["reply_markup"]
        assert kb is not None
        button_texts = [
            b["text"] for row in kb["inline_keyboard"] for b in row
        ]
        assert any("Chart" in t for t in button_texts)
        assert any("Stop" in t for t in button_texts)


class TestMute:
    def test_mute_silences_periodic_updates(self, monitor, fake_telegram):
        monitor.training_tracker.mute()
        fake_telegram.reset()
        for i in range(1, 11):
            monitor.training_tracker.report(
                TrainingMetrics(epoch=i, loss=1.0 / i)
            )
        # No progress messages should have been sent (training-detected goes
        # through before mute is checked, but periodic updates are gated)
        progress = [m for m in fake_telegram.messages if "Epoch" in m["text"]]
        assert progress == []


class TestTrainingEnd:
    def test_report_training_end_fires_callback(
        self, monitor, fake_telegram
    ):
        # Need at least one metric so the summary is meaningful
        monitor.training_tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        fake_telegram.reset()
        monitor.training_tracker.report_training_end()
        # _on_training_end (wired by ColabMonitor) sends a "Training complete"
        # style message with a [Chart][Save][Disconnect] keyboard
        msg = fake_telegram.find_message("Training complete") or \
            fake_telegram.find_message("Training Complete") or \
            fake_telegram.find_message("training complete")
        assert msg is not None, (
            f"expected training-complete message, got: "
            f"{[m['text'][:60] for m in fake_telegram.messages]}"
        )
        assert msg["reply_markup"] is not None

    def test_training_end_clears_is_training(self, monitor):
        monitor.training_tracker.report(TrainingMetrics(epoch=1, loss=0.5))
        assert monitor.training_tracker.is_training is True
        monitor.training_tracker.report_training_end()
        assert monitor.training_tracker.is_training is False
        assert monitor.state.is_training is False
