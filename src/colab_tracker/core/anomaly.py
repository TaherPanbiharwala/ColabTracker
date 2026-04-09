import logging
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

logger = logging.getLogger("colab_tracker")


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class Anomaly:
    severity: Severity
    title: str
    description: str
    metric_name: str
    current_value: Optional[float] = None
    expected_value: Optional[float] = None
    epoch: Optional[int] = None


@dataclass
class AnomalyConfig:
    """All thresholds are user-configurable via settings."""

    loss_spike_factor: float = 5.0        # alert if loss > N * rolling_avg
    loss_rolling_window: int = 5          # rolling average window size
    plateau_epochs: int = 10              # epochs without improvement
    plateau_threshold: float = 0.001      # minimum relative improvement
    accuracy_drop_pct: float = 5.0        # alert if accuracy drops > N points
    stall_minutes: float = 5.0            # alert if no metrics for N minutes
    nan_auto_stop: bool = False           # auto-stop on NaN (user opt-in)


class AnomalyDetector:
    """Watches training metrics history for suspicious patterns."""

    def __init__(self, config: Optional[AnomalyConfig] = None) -> None:
        self.config = config or AnomalyConfig()
        self._last_alert_epoch: Optional[int] = None  # prevent duplicate alerts

    def check(self, history: list) -> Optional[Anomaly]:
        """
        Check the full metrics history for anomalies.
        Returns the highest-severity anomaly found, or None.
        Called after every new metric report.
        """
        if len(history) < 2:
            return None

        current = history[-1]
        epoch = current.epoch

        # Don't alert on same epoch twice
        if epoch is not None and epoch == self._last_alert_epoch:
            return None

        # Check in order of severity (highest first)
        anomaly = (
            self._check_nan_inf(current, epoch)
            or self._check_loss_spike(history, epoch)
            or self._check_accuracy_drop(history, epoch)
            or self._check_plateau(history, epoch)
        )

        if anomaly and epoch is not None:
            self._last_alert_epoch = epoch

        return anomaly

    def _check_nan_inf(self, current: object, epoch: Optional[int]) -> Optional[Anomaly]:
        """CRITICAL: loss is NaN or Inf."""
        loss = getattr(current, "loss", None)
        if loss is None:
            return None
        # A framework hook could feed us a tensor, string, or None-like object.
        # math.isnan/isinf only accept real numbers — coerce defensively so a
        # bad input doesn't crash the monitor thread.
        try:
            loss_f = float(loss)
        except (TypeError, ValueError):
            return None
        if math.isnan(loss_f) or math.isinf(loss_f):
            label = "NaN" if math.isnan(loss_f) else "Inf"
            return Anomaly(
                severity=Severity.CRITICAL,
                title=f"Loss is {label}",
                description=(
                    f"Loss became {label} at epoch {epoch}. "
                    "This usually means exploding gradients, bad learning rate, "
                    "or corrupted data."
                ),
                metric_name="loss",
                current_value=loss_f,
                epoch=epoch,
            )
        return None

    def _check_loss_spike(self, history: list, epoch: Optional[int]) -> Optional[Anomaly]:
        """WARNING: loss spiked significantly above rolling average."""
        losses = [
            m.loss
            for m in history
            if getattr(m, "loss", None) is not None
            and math.isfinite(m.loss)  # type: ignore[arg-type]
        ]
        if len(losses) < self.config.loss_rolling_window + 1:
            return None

        current_loss = losses[-1]
        # Exclude current value from rolling average (prevents spike inflating its own avg)
        window = losses[-(self.config.loss_rolling_window + 1):-1]
        rolling_avg = sum(window) / len(window)

        if rolling_avg > 0 and current_loss > rolling_avg * self.config.loss_spike_factor:
            spike_factor = current_loss / rolling_avg
            return Anomaly(
                severity=Severity.WARNING,
                title=f"Loss spiked {spike_factor:.1f}×",
                description=(
                    f"Loss jumped from avg {rolling_avg:.4f} to {current_loss:.4f} "
                    f"at epoch {epoch}. This may indicate exploding gradients "
                    f"or a corrupted batch."
                ),
                metric_name="loss",
                current_value=current_loss,
                expected_value=rolling_avg,
                epoch=epoch,
            )
        return None

    def _check_accuracy_drop(
        self, history: list, epoch: Optional[int]
    ) -> Optional[Anomaly]:
        """WARNING: accuracy dropped significantly."""
        accs = [
            (m.epoch, m.accuracy)
            for m in history
            if getattr(m, "accuracy", None) is not None
            and m.epoch is not None
        ]
        if len(accs) < 2:
            return None

        prev_acc = accs[-2][1]
        curr_acc = accs[-1][1]

        # Normalize EACH value independently: frameworks can switch between
        # [0,1] and [0,100] ranges across epochs (e.g. Keras uses [0,1] on
        # train_accuracy but [0,100] on custom metrics). Old code decided
        # once based on prev_acc and then mangled curr_acc when the ranges
        # disagreed. Now: if a value looks like a fraction, multiply it.
        if prev_acc is not None and prev_acc <= 1.0:
            prev_acc = prev_acc * 100
        if curr_acc is not None and curr_acc <= 1.0:
            curr_acc = curr_acc * 100  # type: ignore[operator]

        drop = prev_acc - curr_acc  # type: ignore[operator]
        if drop > self.config.accuracy_drop_pct:
            return Anomaly(
                severity=Severity.WARNING,
                title=f"Accuracy dropped {drop:.1f}%",
                description=(
                    f"Accuracy fell from {prev_acc:.1f}% to {curr_acc:.1f}% "
                    f"at epoch {epoch}."
                ),
                metric_name="accuracy",
                current_value=curr_acc,
                expected_value=prev_acc,
                epoch=epoch,
            )
        return None

    def _check_plateau(self, history: list, epoch: Optional[int]) -> Optional[Anomaly]:
        """INFO: loss hasn't improved for N epochs."""
        losses = [
            m.loss
            for m in history
            if getattr(m, "loss", None) is not None
            and math.isfinite(m.loss)  # type: ignore[arg-type]
        ]
        if len(losses) < self.config.plateau_epochs:
            return None

        recent = losses[-self.config.plateau_epochs:]
        best_recent = min(recent)
        oldest_recent = recent[0]

        # Epsilon guard: exact == 0 misses tiny near-zero values that still
        # cause floating-point underflow / meaningless relative improvement.
        if abs(oldest_recent) < 1e-9:
            return None

        improvement = (oldest_recent - best_recent) / abs(oldest_recent)
        if improvement < self.config.plateau_threshold:
            return Anomaly(
                severity=Severity.INFO,
                title=f"Loss plateau ({self.config.plateau_epochs} epochs)",
                description=(
                    f"Loss hasn't improved significantly in the last "
                    f"{self.config.plateau_epochs} epochs "
                    f"(best: {best_recent:.4f}, oldest: {oldest_recent:.4f}). "
                    f"Consider reducing learning rate or stopping early."
                ),
                metric_name="loss",
                current_value=best_recent,
                epoch=epoch,
            )
        return None
