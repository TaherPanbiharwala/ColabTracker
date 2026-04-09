"""Tests for AnomalyDetector."""

import math
from unittest.mock import MagicMock

import pytest

from colab_tracker.core.anomaly import AnomalyConfig, AnomalyDetector, Severity
from colab_tracker.core.tracker import TrainingMetrics


def _make_history(*losses, accuracy=None):
    """Build a list of TrainingMetrics with the given loss values."""
    return [
        TrainingMetrics(epoch=i + 1, loss=l, accuracy=accuracy)
        for i, l in enumerate(losses)
    ]


class TestNaNInf:
    def test_nan_loss_is_critical(self):
        detector = AnomalyDetector()
        history = _make_history(0.5, 0.4, float("nan"))
        anomaly = detector.check(history)
        assert anomaly is not None
        assert anomaly.severity == Severity.CRITICAL
        assert "NaN" in anomaly.title

    def test_inf_loss_is_critical(self):
        detector = AnomalyDetector()
        history = _make_history(0.5, 0.4, float("inf"))
        anomaly = detector.check(history)
        assert anomaly is not None
        assert anomaly.severity == Severity.CRITICAL
        assert "Inf" in anomaly.title

    def test_no_anomaly_with_normal_loss(self):
        detector = AnomalyDetector()
        history = _make_history(0.5, 0.4, 0.35, 0.3)
        assert detector.check(history) is None

    def test_nan_detected_with_minimal_history(self):
        detector = AnomalyDetector()
        history = _make_history(0.5, float("nan"))
        anomaly = detector.check(history)
        assert anomaly is not None
        assert anomaly.severity == Severity.CRITICAL


class TestLossSpike:
    def test_spike_above_factor_triggers_warning(self):
        detector = AnomalyDetector(AnomalyConfig(loss_spike_factor=5.0, loss_rolling_window=5))
        # Stable loss then a massive spike
        losses = [0.5, 0.48, 0.47, 0.46, 0.45, 0.44, 3.0]
        history = _make_history(*losses)
        anomaly = detector.check(history)
        assert anomaly is not None
        assert anomaly.severity == Severity.WARNING
        assert "spike" in anomaly.title.lower() or "×" in anomaly.title

    def test_spike_below_factor_no_anomaly(self):
        detector = AnomalyDetector(AnomalyConfig(loss_spike_factor=5.0, loss_rolling_window=5))
        losses = [0.5, 0.48, 0.47, 0.46, 0.45, 0.44, 0.55]  # small bump, not 5×
        history = _make_history(*losses)
        assert detector.check(history) is None

    def test_insufficient_history_skips_spike_check(self):
        detector = AnomalyDetector(AnomalyConfig(loss_spike_factor=5.0, loss_rolling_window=5))
        # Only 4 entries — need at least loss_rolling_window + 1 = 6
        history = _make_history(0.5, 0.4, 0.3, 5.0)
        # No spike check, no NaN, so no anomaly
        assert detector.check(history) is None

    def test_spike_excludes_current_from_rolling_avg(self):
        """Current spike must not inflate its own rolling average."""
        detector = AnomalyDetector(AnomalyConfig(loss_spike_factor=3.0, loss_rolling_window=3))
        # Window = [0.3, 0.3, 0.3], current = 2.0 — should be > 3× avg
        history = _make_history(0.3, 0.3, 0.3, 0.3, 2.0)
        anomaly = detector.check(history)
        assert anomaly is not None


class TestAccuracyDrop:
    def test_large_drop_triggers_warning(self):
        detector = AnomalyDetector(AnomalyConfig(accuracy_drop_pct=5.0))
        history = [
            TrainingMetrics(epoch=1, loss=0.3, accuracy=0.90),
            TrainingMetrics(epoch=2, loss=0.3, accuracy=0.80),  # 10% drop
        ]
        anomaly = detector.check(history)
        assert anomaly is not None
        assert anomaly.severity == Severity.WARNING
        assert anomaly.metric_name == "accuracy"

    def test_small_drop_no_anomaly(self):
        detector = AnomalyDetector(AnomalyConfig(accuracy_drop_pct=5.0))
        history = [
            TrainingMetrics(epoch=1, loss=0.3, accuracy=0.90),
            TrainingMetrics(epoch=2, loss=0.3, accuracy=0.88),  # 2% drop — under threshold
        ]
        assert detector.check(history) is None

    def test_accuracy_in_01_range_normalized(self):
        detector = AnomalyDetector(AnomalyConfig(accuracy_drop_pct=5.0))
        history = [
            TrainingMetrics(epoch=1, loss=0.3, accuracy=0.90),
            TrainingMetrics(epoch=2, loss=0.3, accuracy=0.80),
        ]
        anomaly = detector.check(history)
        assert anomaly is not None
        assert anomaly.current_value == pytest.approx(80.0)


class TestPlateau:
    def test_plateau_after_n_epochs(self):
        detector = AnomalyDetector(
            AnomalyConfig(plateau_epochs=5, plateau_threshold=0.001)
        )
        # All same loss — clear plateau
        history = _make_history(0.5, 0.5, 0.5, 0.5, 0.5)
        anomaly = detector.check(history)
        assert anomaly is not None
        assert anomaly.severity == Severity.INFO

    def test_improving_loss_no_plateau(self):
        detector = AnomalyDetector(
            AnomalyConfig(plateau_epochs=5, plateau_threshold=0.001)
        )
        history = _make_history(0.5, 0.45, 0.40, 0.35, 0.30)
        assert detector.check(history) is None

    def test_insufficient_history_skips_plateau(self):
        detector = AnomalyDetector(AnomalyConfig(plateau_epochs=10))
        history = _make_history(0.5, 0.5, 0.5)  # only 3 — need 10
        assert detector.check(history) is None


class TestDeduplication:
    def test_same_epoch_not_alerted_twice(self):
        detector = AnomalyDetector()
        history = _make_history(0.5, float("nan"))
        # First call triggers
        anomaly1 = detector.check(history)
        assert anomaly1 is not None
        # Second call with same epoch should return None
        anomaly2 = detector.check(history)
        assert anomaly2 is None

    def test_new_epoch_can_trigger_again(self):
        detector = AnomalyDetector()
        history = _make_history(0.5, float("nan"))
        detector.check(history)  # alert epoch 2

        history2 = history + [TrainingMetrics(epoch=3, loss=float("nan"))]
        anomaly = detector.check(history2)
        assert anomaly is not None


class TestCustomThresholds:
    def test_custom_spike_factor_respected(self):
        detector = AnomalyDetector(AnomalyConfig(loss_spike_factor=2.0, loss_rolling_window=3))
        # avg ≈ 0.4, current = 1.0 — 2.5×, should trigger with factor=2.0 but not 5.0
        history = _make_history(0.4, 0.4, 0.4, 0.4, 1.0)
        anomaly = detector.check(history)
        assert anomaly is not None

    def test_higher_spike_factor_suppresses_alert(self):
        detector = AnomalyDetector(AnomalyConfig(loss_spike_factor=10.0, loss_rolling_window=3))
        history = _make_history(0.4, 0.4, 0.4, 0.4, 1.0)
        assert detector.check(history) is None
