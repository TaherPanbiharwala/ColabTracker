import atexit
import contextlib
import logging
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger("colab_tracker")


class CompletionDetector:
    """
    Detects when a notebook has finished running.

    Uses three strategies:
    1. atexit handler — fires when Python process exits normally
    2. Idle timeout — if no cell runs for N seconds after last cell completes
    3. Explicit — user calls colab_tracker.done()
    """

    def __init__(self, state: Any, on_complete: Callable, idle_timeout: float = 60) -> None:
        self.state = state
        self.on_complete = on_complete
        self.idle_timeout = idle_timeout
        self._timer: Optional[threading.Timer] = None
        self._completed = False
        # Guards the _completed check-and-set so atexit + idle timer +
        # explicit done() can't all fire the callback (which would send
        # duplicate Telegram messages and disconnect the GPU twice).
        self._lock = threading.Lock()

        atexit.register(self._on_atexit)

    def cell_finished(self) -> None:
        """Called after each cell completes. Resets the idle timer."""
        self._cancel_timer()
        if self.idle_timeout > 0:
            self._timer = threading.Timer(self.idle_timeout, self._on_idle_timeout)
            self._timer.daemon = True
            self._timer.start()

    def mark_complete(self) -> None:
        """Explicit completion signal from user."""
        self._trigger_complete("explicit")

    def _on_idle_timeout(self) -> None:
        if not self.state.get_is_executing():
            self._trigger_complete("idle_timeout")

    def _on_atexit(self) -> None:
        self._trigger_complete("process_exit")

    def _trigger_complete(self, reason: str) -> None:
        """Fire the completion callback exactly once."""
        with self._lock:
            if self._completed:
                return
            self._completed = True
        self._cancel_timer()

        logger.debug(f"[ColabTracker] Completion detected: {reason}")
        try:
            self.on_complete(reason)
        except Exception as e:
            logger.warning(f"[ColabTracker] Completion handler error: {e}")

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def cleanup(self) -> None:
        self._cancel_timer()
        with contextlib.suppress(Exception):
            atexit.unregister(self._on_atexit)
