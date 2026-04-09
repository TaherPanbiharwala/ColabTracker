"""Tests for TrainingInterruptor."""

import threading
from unittest.mock import MagicMock, patch

import pytest

from colab_tracker.control.interrupt import TrainingInterruptor
from colab_tracker.core.state import SharedState


@pytest.fixture
def state():
    return SharedState()


@pytest.fixture
def interruptor(state):
    return TrainingInterruptor(state)


class TestShouldStop:
    def test_false_initially(self, interruptor):
        assert interruptor.should_stop() is False

    def test_true_after_request_stop(self, interruptor, state):
        with patch("_thread.interrupt_main"):
            interruptor.request_stop()
        assert interruptor.should_stop() is True

    def test_false_after_reset(self, interruptor, state):
        state.stop_requested = True
        interruptor.reset()
        assert interruptor.should_stop() is False


class TestRequestStop:
    def test_sets_stop_requested(self, interruptor, state):
        with patch("_thread.interrupt_main"):
            interruptor.request_stop()
        assert state.stop_requested is True

    def test_calls_framework_stop_first(self, interruptor):
        framework_stop = MagicMock()
        interruptor.set_framework_stop(framework_stop)
        result = interruptor.request_stop()
        framework_stop.assert_called_once()
        assert "Graceful" in result

    def test_falls_back_to_interrupt_if_no_framework_stop(self, interruptor):
        with patch("_thread.interrupt_main") as mock_interrupt:
            result = interruptor.request_stop()
        mock_interrupt.assert_called_once()
        assert "KeyboardInterrupt" in result

    def test_falls_back_to_interrupt_if_framework_stop_raises(self, interruptor):
        def bad_stop():
            raise RuntimeError("framework crashed")

        interruptor.set_framework_stop(bad_stop)
        with patch("_thread.interrupt_main") as mock_interrupt:
            result = interruptor.request_stop()
        mock_interrupt.assert_called_once()
        assert "KeyboardInterrupt" in result

    def test_returns_error_message_if_interrupt_fails(self, interruptor):
        with patch("_thread.interrupt_main", side_effect=Exception("failed")):
            result = interruptor.request_stop()
        assert "Could not interrupt" in result


class TestReset:
    def test_clears_stop_requested(self, interruptor, state):
        state.stop_requested = True
        interruptor.reset()
        assert state.stop_requested is False

    def test_clears_framework_stop(self, interruptor):
        interruptor.set_framework_stop(MagicMock())
        interruptor.reset()
        # After reset, no framework stop should be called
        with patch("_thread.interrupt_main"):
            result = interruptor.request_stop()
        assert "KeyboardInterrupt" in result
