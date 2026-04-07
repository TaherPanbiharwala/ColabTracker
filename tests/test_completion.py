import time
from unittest.mock import MagicMock

from colab_tracker.core.completion import CompletionDetector
from colab_tracker.core.state import SharedState


class TestCompletionDetector:
    def test_explicit_completion_fires_once(self):
        state = SharedState()
        callback = MagicMock()
        detector = CompletionDetector(state, callback, idle_timeout=0)
        detector.mark_complete()
        detector.mark_complete()  # second call must be no-op
        callback.assert_called_once_with("explicit")

    def test_idle_timeout_fires_when_not_executing(self):
        state = SharedState()
        state.is_executing = False
        callback = MagicMock()
        detector = CompletionDetector(state, callback, idle_timeout=0.01)
        detector.cell_finished()
        time.sleep(0.2)  # let timer fire
        callback.assert_called_once_with("idle_timeout")

    def test_idle_timeout_skipped_when_executing(self):
        state = SharedState()
        state.is_executing = True
        callback = MagicMock()
        detector = CompletionDetector(state, callback, idle_timeout=0.01)
        detector.cell_finished()
        time.sleep(0.2)
        callback.assert_not_called()

    def test_cleanup_cancels_timer(self):
        state = SharedState()
        state.is_executing = False
        callback = MagicMock()
        detector = CompletionDetector(state, callback, idle_timeout=60)
        detector.cell_finished()
        detector.cleanup()
        time.sleep(0.1)
        callback.assert_not_called()

    def test_cell_finished_resets_timer(self):
        """Second cell_finished should restart (not stack) the idle timer."""
        state = SharedState()
        state.is_executing = False
        callback = MagicMock()
        detector = CompletionDetector(state, callback, idle_timeout=60)
        detector.cell_finished()
        first_timer = detector._timer
        detector.cell_finished()
        second_timer = detector._timer
        assert first_timer is not second_timer
        detector.cleanup()
