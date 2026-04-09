import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger("colab_tracker")


@dataclass
class TrainingMetrics:
    """Single snapshot of training metrics at one point in time."""

    epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    step: Optional[int] = None
    total_steps: Optional[int] = None
    loss: Optional[float] = None
    val_loss: Optional[float] = None
    accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None
    learning_rate: Optional[float] = None
    # Extras: arbitrary metrics from colab_tracker.log(**kwargs)
    extras: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class TrainingTracker:
    """
    Aggregates training metrics from any source (framework hooks or manual log() calls).
    Handles periodic Telegram reporting and rate limiting.
    """

    def __init__(self, state: Any, notifier: Any, settings: Any) -> None:
        self.state = state
        self.notifier = notifier
        self.settings = settings
        self._lock = threading.Lock()

        # Metrics history
        self.metrics_history: list[TrainingMetrics] = []
        self.training_start_time: Optional[float] = None

        # Rate limiting for Telegram updates
        self._last_update_sent: float = 0
        self._epochs_since_last_update: int = 0
        self._muted: bool = False

        # Best metrics tracking
        self.best_loss: Optional[float] = None
        self.best_loss_epoch: Optional[int] = None
        self.best_accuracy: Optional[float] = None
        self.best_accuracy_epoch: Optional[int] = None

        # Anomaly detector reference (set by monitor.py after construction)
        self.anomaly_detector: Any = None

        # Callback for training end (set by monitor.py)
        self._on_training_end: Optional[Callable] = None

    @property
    def is_training(self) -> bool:
        """Delegate to SharedState so there's a single source of truth."""
        return self.state.get_is_training()

    def report(self, metrics: TrainingMetrics) -> None:
        """
        Called by framework hooks or manual log() with new metrics.
        Single entry point for ALL training data.
        """
        with self._lock:
            # Detect training start
            if not self.state.get_is_training():
                self.state.set_is_training(True)
                self.training_start_time = time.time()
                self._notify_training_start()

            self.metrics_history.append(metrics)
            self._update_best(metrics)
            self._epochs_since_last_update += 1

            # Check for anomalies
            if self.anomaly_detector and metrics.loss is not None:
                try:
                    anomaly = self.anomaly_detector.check(self.metrics_history)
                    if anomaly:
                        self._send_anomaly_alert(anomaly)
                except Exception as e:
                    logger.warning(f"[ColabTracker] Anomaly check error: {e}")

            # Send periodic update if due
            if self._should_send_update(metrics):
                self._send_periodic_update(metrics)

    def report_training_end(self, final_metrics: Optional[dict] = None) -> None:
        """Called when training finishes (framework callback or explicit)."""
        with self._lock:
            # Flush any pending rate-limited update so the last batch of
            # metrics isn't lost when it didn't cross the epoch/time
            # threshold. Only flush if there are unsent epochs to avoid
            # duplicating a just-sent update.
            if self._epochs_since_last_update > 0 and self.metrics_history:
                try:
                    self._send_periodic_update(self.metrics_history[-1])
                except Exception as e:
                    logger.warning(f"[ColabTracker] Final periodic flush failed: {e}")

            self.state.set_is_training(False)
            if self._on_training_end:
                try:
                    self._on_training_end(self._build_final_summary())
                except Exception as e:
                    logger.warning(f"[ColabTracker] Training end callback error: {e}")

    def get_latest(self) -> Optional[TrainingMetrics]:
        """Get most recent metrics snapshot."""
        with self._lock:
            return self.metrics_history[-1] if self.metrics_history else None

    def get_history(self) -> list[TrainingMetrics]:
        """Get full metrics history (for chart generation)."""
        with self._lock:
            return list(self.metrics_history)

    def mute(self) -> None:
        """Mute periodic updates (user tapped 'Mute' button)."""
        with self._lock:
            self._muted = True

    def unmute(self) -> None:
        with self._lock:
            self._muted = False

    def _update_best(self, m: TrainingMetrics) -> None:
        if m.loss is not None and (self.best_loss is None or m.loss < self.best_loss):
            self.best_loss = m.loss
            self.best_loss_epoch = m.epoch
        if m.accuracy is not None and (
            self.best_accuracy is None or m.accuracy > self.best_accuracy
        ):
            self.best_accuracy = m.accuracy
            self.best_accuracy_epoch = m.epoch

    def _should_send_update(self, metrics: TrainingMetrics) -> bool:
        # Called under self._lock from report() — no additional lock needed.
        # mute()/unmute() acquire self._lock independently.
        if self._muted:
            return False
        now = time.time()
        time_interval = self.settings.metrics_time_interval * 60  # minutes → seconds
        epoch_interval = self.settings.metrics_interval
        time_due = (now - self._last_update_sent) >= time_interval
        epoch_due = self._epochs_since_last_update >= epoch_interval
        return time_due or epoch_due

    def _send_periodic_update(self, metrics: TrainingMetrics) -> None:
        try:
            from colab_tracker.notifications.formatters import format_training_update
            from colab_tracker.notifications.notify import build_inline_keyboard

            msg = format_training_update(
                metrics=metrics,
                elapsed=self._training_elapsed(),
                eta=self._estimate_eta(metrics),
                gpu_stats=None,
            )
            keyboard = build_inline_keyboard(
                [
                    [
                        {"text": "📈 Chart", "callback_data": "chart"},
                        {"text": "⏹ Stop training", "callback_data": "stop_training"},
                    ],
                    [
                        {"text": "🔕 Mute updates", "callback_data": "mute_training"},
                    ],
                ]
            )
            self.notifier.send_message(msg, reply_markup=keyboard, silent=True)
            self._last_update_sent = time.time()
            self._epochs_since_last_update = 0
        except Exception as e:
            logger.warning(f"[ColabTracker] Training update send failed: {e}")

    def _send_anomaly_alert(self, anomaly: Any) -> None:
        try:
            from colab_tracker.notifications.formatters import format_anomaly_alert
            from colab_tracker.notifications.notify import build_inline_keyboard

            msg = format_anomaly_alert(anomaly)
            keyboard = build_inline_keyboard(
                [
                    [
                        {"text": "⏹ Stop training", "callback_data": "stop_training"},
                        {"text": "▶ Continue", "callback_data": "continue_training"},
                    ],
                    [
                        {"text": "🤖 Ask AI", "callback_data": "ask_ai_anomaly"},
                    ],
                ]
            )
            self.notifier.send_message(msg, reply_markup=keyboard)
        except Exception as e:
            logger.warning(f"[ColabTracker] Anomaly alert failed: {e}")

    def _notify_training_start(self) -> None:
        try:
            self.notifier.send_message(
                "🏋️ <b>Training detected</b>\n"
                "Tracking metrics automatically. "
                "Use /metrics for latest values, /chart for plots."
            )
        except Exception as e:
            logger.warning(f"[ColabTracker] Training start notification failed: {e}")

    def _training_elapsed(self) -> str:
        if self.training_start_time is None:
            return "0s"
        elapsed = int(time.time() - self.training_start_time)
        h, r = divmod(elapsed, 3600)
        m, s = divmod(r, 60)
        if h > 0:
            return f"{h}h {m}m"
        elif m > 0:
            return f"{m}m {s}s"
        return f"{s}s"

    def _estimate_eta(self, current: TrainingMetrics) -> Optional[str]:
        """Estimate remaining time based on epoch progress."""
        if (
            current.epoch is None
            or current.total_epochs is None
            or current.epoch <= 0
            or self.training_start_time is None
        ):
            return None
        elapsed = time.time() - self.training_start_time
        per_epoch = elapsed / current.epoch
        remaining_epochs = current.total_epochs - current.epoch
        remaining_secs = int(per_epoch * remaining_epochs)
        h, r = divmod(remaining_secs, 3600)
        m, _ = divmod(r, 60)
        if h > 0:
            return f"~{h}h {m}m"
        return f"~{m}m"

    def _build_final_summary(self) -> dict:
        return {
            "total_epochs": len(self.metrics_history),
            "final_loss": self.metrics_history[-1].loss if self.metrics_history else None,
            "final_accuracy": (self.metrics_history[-1].accuracy if self.metrics_history else None),
            "best_loss": self.best_loss,
            "best_loss_epoch": self.best_loss_epoch,
            "best_accuracy": self.best_accuracy,
            "best_accuracy_epoch": self.best_accuracy_epoch,
            "duration": self._training_elapsed(),
        }
