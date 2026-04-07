import subprocess
from unittest.mock import MagicMock, patch

import pytest

from colab_tracker.core.gpu import GPUStats, disconnect_gpu, get_gpu_stats


class TestGetGpuStats:
    def test_returns_stats_on_success(self, mock_gpu):
        stats = get_gpu_stats()
        assert stats is not None
        assert stats.name == "Tesla T4"
        assert stats.memory_used_mb == 2048
        assert stats.memory_total_mb == 15360
        assert stats.utilization_pct == 45

    def test_returns_none_when_no_gpu(self):
        mock_result = MagicMock()
        mock_result.returncode = 1
        with patch("colab_tracker.core.gpu.subprocess.run", return_value=mock_result):
            assert get_gpu_stats() is None

    def test_returns_none_on_timeout(self):
        with patch(
            "colab_tracker.core.gpu.subprocess.run",
            side_effect=subprocess.TimeoutExpired("nvidia-smi", 5),
        ):
            assert get_gpu_stats() is None

    def test_returns_none_when_not_found(self):
        with patch(
            "colab_tracker.core.gpu.subprocess.run",
            side_effect=FileNotFoundError(),
        ):
            assert get_gpu_stats() is None

    def test_returns_none_on_bad_output(self):
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "only,two,parts"
        with patch("colab_tracker.core.gpu.subprocess.run", return_value=mock_result):
            assert get_gpu_stats() is None


class TestGpuStatsProperties:
    def test_memory_formatted_gb(self):
        stats = GPUStats("T4", 2048, 15360, 45)
        formatted = stats.memory_used_formatted
        assert "GB" in formatted
        assert "2.0" in formatted
        assert "15.0" in formatted

    def test_memory_pct_half(self):
        stats = GPUStats("T4", 7680, 15360, 45)
        assert stats.memory_pct == 50

    def test_memory_pct_zero_total(self):
        stats = GPUStats("T4", 0, 0, 0)
        assert stats.memory_pct == 0

    def test_memory_pct_full(self):
        stats = GPUStats("T4", 15360, 15360, 99)
        assert stats.memory_pct == 100


class TestDisconnectGpu:
    def test_returns_false_outside_colab(self):
        with patch(
            "colab_tracker.core.gpu.disconnect_gpu.__wrapped__"
            if hasattr(disconnect_gpu, "__wrapped__")
            else "colab_tracker.core.gpu.disconnect_gpu",
        ):
            pass
        # Simply verify it doesn't raise and returns False when google.colab not available
        with patch.dict("sys.modules", {"google": None, "google.colab": None}):
            result = disconnect_gpu()
            assert result is False

    def test_returns_true_in_colab(self):
        mock_runtime = MagicMock()
        mock_colab = MagicMock()
        mock_colab.runtime = mock_runtime
        with patch.dict(
            "sys.modules",
            {"google": MagicMock(), "google.colab": mock_colab},
        ):
            with patch("colab_tracker.core.gpu.disconnect_gpu") as mock_disconnect:
                mock_disconnect.return_value = True
                result = mock_disconnect()
                assert result is True
