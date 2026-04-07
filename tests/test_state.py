import time

from colab_tracker.core.state import SharedState


class TestSharedState:
    def test_initial_state(self):
        state = SharedState()
        assert state.cells_completed == 0
        assert state.cells_failed == 0
        assert state.is_active is True
        assert state.stop_requested is False

    def test_record_successful_cell(self):
        state = SharedState()
        state.record_cell_start("print('hello')")
        state.record_cell_complete(success=True)
        assert state.cells_completed == 1
        assert state.cells_failed == 0
        assert len(state.cell_history) == 1
        assert state.cell_history[0].success is True

    def test_record_failed_cell(self):
        state = SharedState()
        state.record_cell_start("bad code")
        state.record_cell_complete(
            success=False, error_type="SyntaxError", error_message="invalid syntax"
        )
        assert state.cells_completed == 0
        assert state.cells_failed == 1
        assert state.cell_history[0].error_type == "SyntaxError"

    def test_is_executing_flag(self):
        state = SharedState()
        assert state.is_executing is False
        state.record_cell_start("x = 1")
        assert state.is_executing is True
        state.record_cell_complete(success=True)
        assert state.is_executing is False

    def test_summary(self):
        state = SharedState()
        state.record_cell_start("ok")
        state.record_cell_complete(success=True)
        state.record_cell_start("bad")
        state.record_cell_complete(success=False, error_type="Err", error_message="msg")
        summary = state.get_summary()
        assert summary["cells_total"] == 2
        assert summary["cells_success"] == 1
        assert summary["cells_failed"] == 1
        assert len(summary["errors"]) == 1
        assert summary["errors"][0]["type"] == "Err"

    def test_cell_source_truncated(self):
        state = SharedState()
        state.record_cell_start("x" * 10000)
        state.record_cell_complete(success=True)
        assert len(state.cell_history[0].source) <= 500

    def test_elapsed_formatted_seconds(self):
        state = SharedState()
        state.start_time = time.time() - 45
        assert state.elapsed_formatted() == "45s"

    def test_elapsed_formatted_minutes(self):
        state = SharedState()
        state.start_time = time.time() - 125
        assert state.elapsed_formatted() == "2m 5s"

    def test_elapsed_formatted_hours(self):
        state = SharedState()
        state.start_time = time.time() - 3661
        assert state.elapsed_formatted() == "1h 1m 1s"

    def test_reset_clears_counters(self):
        state = SharedState()
        state.record_cell_start("x")
        state.record_cell_complete(success=True)
        state.record_cell_start("y")
        state.record_cell_complete(success=False, error_type="E", error_message="m")
        assert state.cells_completed == 1
        assert state.cells_failed == 1

        state.reset()
        assert state.cells_completed == 0
        assert state.cells_failed == 0
        assert len(state.cell_history) == 0
        assert state.stop_requested is False

    def test_reset_restarts_timer(self):
        state = SharedState()
        before = state.start_time
        time.sleep(0.05)
        state.reset()
        assert state.start_time > before
