"""
colab-tracker — Monitor your Colab notebooks from your phone.

Usage:
    !pip install colab-tracker
    import colab_tracker
    colab_tracker.start()
"""

from typing import Any, Optional

from colab_tracker.config.settings import ColabTrackerSettings

__version__ = "0.1.0"
__all__ = ["start", "stop", "done", "log", "should_stop"]

# Module-level singleton
_tracker_instance = None


def start(
    auto_disconnect: bool = True,
    disconnect_delay: int = 30,
    debug: bool = False,
    # Phase 2 params
    metrics_interval: int = 5,
    metrics_time_interval: int = 10,
    anomaly_detection: bool = True,
    auto_stop_on_critical: bool = False,
    drive_folder: str = "ColabTracker_Results",
    # Phase 3: AI patching
    provider: Optional[str] = "auto",
    mode: str = "notify",
    max_retries: int = 2,
    daily_cost_cap: float = 0,
    **kwargs: Any,
) -> None:
    """
    Initialize ColabTracker monitoring. Call this at the top of your notebook.

    Args:
        auto_disconnect: Disconnect GPU when notebook finishes (saves compute units)
        disconnect_delay: Seconds to wait before disconnecting
        debug: Enable debug logging
        metrics_interval: Send training update every N epochs
        metrics_time_interval: Or every N minutes (whichever comes first)
        anomaly_detection: Detect loss spikes, NaN, plateaus
        auto_stop_on_critical: Auto-stop training on NaN/Inf loss
        drive_folder: Google Drive folder name for /save results
        provider: LLM provider for AI patching ("auto", "groq", "gemini", etc.)
        mode: "notify" | "suggest" | "auto"
        max_retries: Max auto-fix retries per cell (0-5)
        daily_cost_cap: Max daily AI spending in USD (0 = no cap)
    """
    global _tracker_instance

    if _tracker_instance is not None:
        print("[ColabTracker] Already running. Call colab_tracker.stop() first to restart.")
        return

    settings = ColabTrackerSettings(
        auto_disconnect=auto_disconnect,
        disconnect_delay=disconnect_delay,
        debug=debug,
        metrics_interval=metrics_interval,
        metrics_time_interval=metrics_time_interval,
        anomaly_detection=anomaly_detection,
        auto_stop_on_critical=auto_stop_on_critical,
        drive_folder=drive_folder,
        provider=provider,
        mode=mode,
        max_retries=max_retries,
        daily_cost_cap=daily_cost_cap,
    )

    # Import here to avoid circular imports and import-time side effects
    from colab_tracker.core.monitor import ColabMonitor

    _tracker_instance = ColabMonitor(settings)
    _tracker_instance.activate()


def stop() -> None:
    """Stop monitoring, cleanup threads, restore hooks."""
    global _tracker_instance
    if _tracker_instance is not None:
        _tracker_instance.deactivate()
        _tracker_instance = None


def done() -> None:
    """Signal notebook completion. Sends notification + starts keepalive timer."""
    if _tracker_instance is not None:
        _tracker_instance.mark_complete()


def log(
    epoch: Optional[int] = None,
    loss: Optional[float] = None,
    accuracy: Optional[float] = None,
    val_loss: Optional[float] = None,
    val_accuracy: Optional[float] = None,
    learning_rate: Optional[float] = None,
    step: Optional[int] = None,
    total_epochs: Optional[int] = None,
    total_steps: Optional[int] = None,
    **extras: Any,
) -> None:
    """
    Manually report training metrics. Use this in custom PyTorch training loops.

    Example:
        for epoch in range(100):
            loss = train_one_epoch()
            val_loss = evaluate()
            colab_tracker.log(epoch=epoch, loss=loss, val_loss=val_loss)
            if colab_tracker.should_stop():
                break
    """
    if _tracker_instance is not None and hasattr(_tracker_instance, "training_tracker"):
        from colab_tracker.frameworks.manual import manual_log

        manual_log(
            _tracker_instance.training_tracker,
            epoch=epoch,
            loss=loss,
            accuracy=accuracy,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            learning_rate=learning_rate,
            step=step,
            total_epochs=total_epochs,
            total_steps=total_steps,
            **extras,
        )


def should_stop() -> bool:
    """
    Check if the user requested training stop from Telegram.

    Use this in custom PyTorch training loops:

        for epoch in range(100):
            train()
            if colab_tracker.should_stop():
                print("Stopping — requested via Telegram")
                break
    """
    if _tracker_instance is not None and hasattr(_tracker_instance, "interruptor"):
        return _tracker_instance.interruptor.should_stop()
    return False
