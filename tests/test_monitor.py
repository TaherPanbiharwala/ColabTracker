from unittest.mock import MagicMock, patch

import pytest

from colab_tracker.config.settings import ColabTrackerSettings
from colab_tracker.core.monitor import ColabMonitor


class TestColabMonitor:
    def test_activate_registers_hooks(
        self, mock_ipython, mock_telegram, mock_colab_secrets, mock_bot_start
    ):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()
        assert mock_ipython.events.register.call_count == 2
        mock_ipython.set_custom_exc.assert_called_once()

    def test_deactivate_unregisters_hooks(
        self, mock_ipython, mock_telegram, mock_colab_secrets, mock_bot_start
    ):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()
        monitor.deactivate()
        assert mock_ipython.events.unregister.call_count == 2

    def test_on_error_returns_none(
        self, mock_ipython, mock_telegram, mock_colab_secrets, mock_bot_start
    ):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()
        result = monitor._on_error(
            shell=MagicMock(),
            etype=ValueError,
            evalue=ValueError("test error"),
            tb=None,
        )
        assert result is None

    def test_on_error_calls_showtraceback(
        self, mock_ipython, mock_telegram, mock_colab_secrets, mock_bot_start
    ):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()
        shell = MagicMock()
        monitor._on_error(
            shell=shell,
            etype=ValueError,
            evalue=ValueError("test error"),
            tb=None,
        )
        shell.showtraceback.assert_called_once()

    def test_cell_tracking(
        self, mock_ipython, mock_telegram, mock_colab_secrets, mock_bot_start
    ):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()

        cell_info = MagicMock()
        cell_info.raw_cell = "print('hello')"
        monitor._on_cell_start(cell_info)

        result = MagicMock()
        result.success = True
        monitor._on_cell_complete(result)

        assert monitor.state.cells_completed == 1
        assert monitor.state.cells_failed == 0

    def test_stop_requested_resets_per_cell(
        self, mock_ipython, mock_telegram, mock_colab_secrets, mock_bot_start
    ):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()

        monitor.state.stop_requested = True

        cell_info = MagicMock()
        cell_info.raw_cell = "x = 1"
        monitor._on_cell_start(cell_info)

        assert monitor.state.stop_requested is False

    def test_raises_without_ipython(self, mock_colab_secrets):
        settings = ColabTrackerSettings(auto_disconnect=False)
        with patch("colab_tracker.core.monitor.get_ipython", return_value=None):
            with pytest.raises(RuntimeError, match="IPython not available"):
                ColabMonitor(settings)
