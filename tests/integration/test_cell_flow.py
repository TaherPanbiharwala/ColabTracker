"""
Cell flow integration: drives the IPython hook chain synthetically.

Uses the `monitor` fixture (fully wired) and the `fake_ipython` recorder to
fire pre_run_cell / post_run_cell / set_custom_exc events as if the user
were actually running cells in Colab. Verifies state, counters, error path.
"""

from __future__ import annotations


class TestCellSuccess:
    def test_increments_completed_counter(self, monitor, fake_ipython, fake_telegram):
        fake_ipython.fire_pre_run_cell("x = 1 + 1")
        fake_ipython.fire_post_run_cell(success=True)
        assert monitor.state.cells_completed == 1
        assert monitor.state.cells_failed == 0

    def test_no_telegram_message_on_success(
        self, monitor, fake_ipython, fake_telegram
    ):
        fake_telegram.reset()  # discard startup message
        fake_ipython.fire_pre_run_cell("x = 1 + 1")
        fake_ipython.fire_post_run_cell(success=True)
        # No new messages — successful cells are silent
        assert fake_telegram.messages == []

    def test_records_cell_duration(self, monitor, fake_ipython):
        fake_ipython.fire_pre_run_cell("y = 2")
        fake_ipython.fire_post_run_cell(success=True)
        assert len(monitor.state.cell_history) == 1
        assert monitor.state.cell_history[0].duration >= 0


class TestCellFailure:
    def test_error_handler_increments_failed_counter(
        self, monitor, fake_ipython, fake_telegram
    ):
        fake_ipython.fire_pre_run_cell("raise ValueError('boom')")
        fake_ipython.fire_exception(ValueError, ValueError("boom"))
        assert monitor.state.cells_failed == 1

    def test_error_sends_notification(self, monitor, fake_ipython, fake_telegram):
        fake_telegram.reset()
        fake_ipython.fire_pre_run_cell("raise ValueError('boom')")
        fake_ipython.fire_exception(ValueError, ValueError("boom"))
        # An error notification should have been queued
        msg = fake_telegram.find_message("ValueError")
        assert msg is not None
        assert "boom" in msg["text"]

    def test_error_includes_inline_keyboard(self, monitor, fake_ipython, fake_telegram):
        fake_telegram.reset()
        fake_ipython.fire_pre_run_cell("raise RuntimeError('x')")
        fake_ipython.fire_exception(RuntimeError, RuntimeError("x"))
        msg = fake_telegram.find_message("RuntimeError")
        assert msg is not None
        assert msg["reply_markup"] is not None
        # The keyboard should offer Disconnect GPU and Summary
        kb = msg["reply_markup"]["inline_keyboard"]
        button_texts = [b["text"] for row in kb for b in row]
        assert any("Disconnect" in t for t in button_texts)


class TestStopFlagReset:
    """The /stop command sets state.stop_requested. Without resetting it on
    every new cell, a stale stop signal would kill subsequent cells. This is
    the regression-protection test for that behavior."""

    def test_stop_requested_is_cleared_on_new_cell(
        self, monitor, fake_ipython
    ):
        # Simulate a /stop request from Telegram
        monitor.state.stop_requested = True
        # Now a new cell starts
        fake_ipython.fire_pre_run_cell("print('next cell')")
        # The flag must have been reset
        assert monitor.state.stop_requested is False
