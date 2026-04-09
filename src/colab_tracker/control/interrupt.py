import _thread
import logging
from typing import Any, Callable, Optional

logger = logging.getLogger("colab_tracker")


class TrainingInterruptor:
    """Handles remote stop requests from Telegram."""

    def __init__(self, state: Any) -> None:
        self.state = state
        self._framework_stop_fn: Optional[Callable] = None

    def set_framework_stop(self, stop_fn: Callable) -> None:
        """
        Register a framework-specific graceful stop function.
        Called by framework hooks when training starts.

        Examples:
            Keras:  lambda: setattr(model, 'stop_training', True)
            HF:     lambda: setattr(control, 'should_training_stop', True)
        """
        self._framework_stop_fn = stop_fn

    def request_stop(self) -> str:
        """
        Attempt to stop training. Tries framework-specific graceful stop first,
        then falls back to KeyboardInterrupt into the main thread.

        Returns a status message describing what was done.
        """
        self.state.set_stop_requested(True)

        # Try framework-specific graceful stop first
        if self._framework_stop_fn is not None:
            try:
                self._framework_stop_fn()
                return "Graceful stop requested. Training will stop after current epoch."
            except Exception as e:
                logger.warning(f"[ColabTracker] Framework stop failed: {e}")

        # Fallback: KeyboardInterrupt into main thread
        try:
            _thread.interrupt_main()
            return "KeyboardInterrupt sent. Cell execution will be interrupted."
        except Exception as e:
            return f"Could not interrupt: {e}"

    def should_stop(self) -> bool:
        """Check if stop was requested. Use in custom PyTorch training loops."""
        return self.state.is_stop_requested()

    def reset(self) -> None:
        """Clear the stop flag (called at start of each new cell by monitor)."""
        self.state.clear_stop_requested()
        self._framework_stop_fn = None
