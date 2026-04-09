"""
Completion flow integration: done() / explicit completion + atexit dedup +
training summary inclusion in the completion message.
"""

from __future__ import annotations

from colab_tracker.core.tracker import TrainingMetrics


class TestExplicitCompletion:
    def test_done_sends_completion_message(self, monitor, fake_telegram):
        fake_telegram.reset()
        monitor.mark_complete()
        msg = fake_telegram.find_message("Notebook finished") or \
            fake_telegram.find_message("✅")
        assert msg is not None

    def test_completion_message_includes_keyboard(
        self, monitor, fake_telegram
    ):
        fake_telegram.reset()
        monitor.mark_complete()
        # The most recent message should have the keyboard with [Chart][Save]
        completion = [
            m for m in fake_telegram.messages if m["reply_markup"] is not None
        ]
        assert len(completion) >= 1
        kb = completion[-1]["reply_markup"]["inline_keyboard"]
        button_texts = [b["text"] for row in kb for b in row]
        assert any("Chart" in t for t in button_texts)
        assert any("Save" in t for t in button_texts)
        assert any("Disconnect" in t for t in button_texts)

    def test_completion_includes_training_summary_when_present(
        self, monitor, fake_telegram
    ):
        # Generate some training data first
        for i in range(1, 4):
            monitor.training_tracker.report(
                TrainingMetrics(epoch=i, loss=1.0 / i, accuracy=0.5 + i * 0.1)
            )
        fake_telegram.reset()
        monitor.mark_complete()
        # The completion message should include final loss
        completion_text = " ".join(m["text"] for m in fake_telegram.messages)
        assert "0.33" in completion_text or "loss" in completion_text.lower()


class TestDeduplication:
    def test_double_done_does_not_double_send(
        self, monitor, fake_telegram
    ):
        fake_telegram.reset()
        monitor.mark_complete()
        first_count = len(fake_telegram.messages)
        monitor.mark_complete()
        second_count = len(fake_telegram.messages)
        # Second mark_complete should be a no-op (CompletionDetector dedups)
        assert second_count == first_count
