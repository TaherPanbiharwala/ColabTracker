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
__all__ = ["start", "stop", "done"]

# Module-level singleton
_tracker_instance = None


def start(
    auto_disconnect: bool = True,
    disconnect_delay: int = 30,
    debug: bool = False,
    # Phase 2+ params (accept but ignore for now, avoids breaking changes later)
    provider: Optional[str] = None,
    mode: str = "notify",
    metrics_interval: int = 5,
    anomaly_detection: bool = True,
    **kwargs: Any,
) -> None:
    """
    Initialize ColabTracker monitoring. Call this at the top of your notebook.

    Args:
        auto_disconnect: Disconnect GPU when notebook finishes (saves compute units)
        disconnect_delay: Seconds to wait before disconnecting (for checkpoint saving)
        debug: Enable debug logging
        provider: (Phase 3) LLM provider for AI patching
        mode: (Phase 3) "notify" | "suggest" | "auto"
        metrics_interval: (Phase 2) Send training update every N epochs
        anomaly_detection: (Phase 2) Detect loss spikes, NaN, stalls
    """
    global _tracker_instance

    if _tracker_instance is not None:
        print("[ColabTracker] Already running. Call colab_tracker.stop() first to restart.")
        return

    settings = ColabTrackerSettings(
        auto_disconnect=auto_disconnect,
        disconnect_delay=disconnect_delay,
        debug=debug,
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
