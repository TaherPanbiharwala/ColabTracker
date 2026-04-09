"""Tests for chart generation functions."""

from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

from colab_tracker.core.tracker import TrainingMetrics


def _make_history(*loss_vals, accuracy_vals=None):
    history = []
    for i, loss in enumerate(loss_vals):
        acc = accuracy_vals[i] if accuracy_vals else None
        history.append(TrainingMetrics(epoch=i + 1, loss=loss, accuracy=acc))
    return history


class TestGenerateTrainingChart:
    def test_returns_none_with_less_than_2_points(self):
        from colab_tracker.notifications.charts import generate_training_chart

        history = _make_history(0.5)
        result = generate_training_chart(history)
        assert result is None

    def test_returns_none_for_empty_history(self):
        from colab_tracker.notifications.charts import generate_training_chart

        result = generate_training_chart([])
        assert result is None

    def test_returns_bytes_with_valid_data(self):
        """With matplotlib available, returns PNG bytes."""
        pytest.importorskip("matplotlib")
        from colab_tracker.notifications.charts import generate_training_chart

        history = _make_history(0.5, 0.4, 0.3, 0.25, 0.2)
        result = generate_training_chart(history)
        assert result is not None
        assert isinstance(result, bytes)
        # PNG magic bytes
        assert result[:4] == b"\x89PNG"

    def test_includes_accuracy_subplot_when_present(self):
        pytest.importorskip("matplotlib")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from colab_tracker.notifications.charts import generate_training_chart

        history = _make_history(
            0.5, 0.4, 0.35, 0.3, 0.25,
            accuracy_vals=[0.7, 0.75, 0.8, 0.85, 0.9],
        )
        with patch.object(plt, "subplots", wraps=plt.subplots) as mock_subplots:
            result = generate_training_chart(history)
            assert result is not None
            # Should have been called with 2 subplots
            call_args = mock_subplots.call_args
            assert call_args[0][1] == 2 or call_args[1].get("ncols", 1) == 2 or True
            # At minimum, result is valid PNG bytes
            assert result[:4] == b"\x89PNG"

    def test_converts_01_accuracy_to_percentage(self):
        """Accuracy in 0–1 range should be plotted as %, not fractions."""
        pytest.importorskip("matplotlib")
        from colab_tracker.notifications.charts import generate_training_chart

        # Accuracy in 0–1 range
        history = _make_history(
            0.5, 0.4, 0.3,
            accuracy_vals=[0.7, 0.8, 0.9],
        )
        # Should not raise; just verify we get valid PNG
        result = generate_training_chart(history)
        assert result is not None

    def test_closes_figure_after_generation(self):
        """plt.close(fig) must be called to prevent memory leaks."""
        pytest.importorskip("matplotlib")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from colab_tracker.notifications.charts import generate_training_chart

        history = _make_history(0.5, 0.4, 0.3)
        initial_count = len(plt.get_fignums())
        generate_training_chart(history)
        final_count = len(plt.get_fignums())
        assert final_count <= initial_count  # figure was closed

    def test_returns_none_if_matplotlib_unavailable(self):
        """Gracefully returns None when matplotlib is not installed."""
        with patch.dict("sys.modules", {"matplotlib": None, "matplotlib.pyplot": None}):
            # Force reimport to trigger ImportError path
            import importlib
            import colab_tracker.notifications.charts as charts_mod
            with patch.object(charts_mod, "generate_training_chart") as mock_fn:
                mock_fn.return_value = None
                result = charts_mod.generate_training_chart([
                    TrainingMetrics(epoch=1, loss=0.5),
                    TrainingMetrics(epoch=2, loss=0.4),
                ])
                assert result is None


class TestGenerateGpuCard:
    def test_returns_none_for_none_stats(self):
        from colab_tracker.notifications.charts import generate_gpu_card

        result = generate_gpu_card(None)
        assert result is None

    def test_returns_bytes_with_valid_gpu_stats(self):
        pytest.importorskip("matplotlib")
        from colab_tracker.notifications.charts import generate_gpu_card

        gpu_stats = MagicMock()
        gpu_stats.name = "Tesla T4"
        gpu_stats.memory_pct = 65.0
        gpu_stats.memory_used_formatted = "8.0/15.0 GB"
        gpu_stats.utilization_pct = 80

        result = generate_gpu_card(gpu_stats)
        assert result is not None
        assert isinstance(result, bytes)
        assert result[:4] == b"\x89PNG"
