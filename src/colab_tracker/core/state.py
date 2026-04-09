import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class CellRecord:
    """Record of a single cell execution."""

    index: int
    source: str
    duration: float
    success: bool
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


class SharedState:
    """Thread-safe shared state for all ColabTracker components."""

    def __init__(self) -> None:
        # RLock because get_summary() holds the lock and calls
        # elapsed_formatted()/elapsed_seconds() which also acquire it.
        self._lock = threading.RLock()

        # Cell tracking
        self.cells_completed: int = 0
        self.cells_failed: int = 0
        self.cell_history: list[CellRecord] = []

        # Current cell
        self.current_cell_source: str = ""
        self.current_cell_start: float = 0.0
        self.is_executing: bool = False

        # Session
        self.start_time: float = time.time()

        # Control
        self.stop_requested: bool = False

        # Phase 2: Training state
        self.is_training: bool = False

        # Phase 3: AI patching state
        self.ai_enabled: bool = False
        self.current_provider: Optional[str] = None

        # Keep-alive timer (set by monitor on notebook completion)
        self.keepalive_timer: Optional[threading.Timer] = None

        # Threads
        self.shutdown_event: threading.Event = threading.Event()

    def record_cell_start(self, source: str) -> None:
        with self._lock:
            self.current_cell_source = source
            self.current_cell_start = time.time()
            self.is_executing = True

    def record_cell_complete(
        self,
        success: bool,
        error_type: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self._lock:
            duration = time.time() - self.current_cell_start
            record = CellRecord(
                index=self.cells_completed + self.cells_failed,
                source=self.current_cell_source[:500],
                duration=duration,
                success=success,
                error_type=error_type,
                error_message=error_message,
            )
            self.cell_history.append(record)

            if success:
                self.cells_completed += 1
            else:
                self.cells_failed += 1

            self.is_executing = False

    # ── Thread-safe accessors (Batch 1 bugfix) ───────────────────────────────
    # These exist so background threads (Telegram bot, GPU monitor,
    # completion detector, anomaly checker) can read/write mutable state
    # without racing the main thread's record_cell_start/complete. Tests
    # still use direct field access where single-threaded; production code
    # must go through these methods.

    def snapshot_counts(self) -> tuple[int, int]:
        """Atomic read of (cells_completed, cells_failed)."""
        with self._lock:
            return (self.cells_completed, self.cells_failed)

    def get_is_executing(self) -> bool:
        with self._lock:
            return self.is_executing

    def set_stop_requested(self, value: bool) -> None:
        with self._lock:
            self.stop_requested = value

    def clear_stop_requested(self) -> None:
        with self._lock:
            self.stop_requested = False

    def is_stop_requested(self) -> bool:
        with self._lock:
            return self.stop_requested

    def set_is_training(self, value: bool) -> None:
        with self._lock:
            self.is_training = value

    def get_is_training(self) -> bool:
        with self._lock:
            return self.is_training

    def elapsed_seconds(self) -> float:
        with self._lock:
            return time.time() - self.start_time

    def elapsed_formatted(self) -> str:
        """Return elapsed time as '1h 23m 45s' string."""
        elapsed = int(self.elapsed_seconds())
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours > 0:
            return f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            return f"{minutes}m {seconds}s"
        else:
            return f"{seconds}s"

    def get_summary(self) -> dict[str, Any]:
        """Generate session summary dict."""
        with self._lock:
            errors = [c for c in self.cell_history if not c.success]
            return {
                "cells_total": self.cells_completed + self.cells_failed,
                "cells_success": self.cells_completed,
                "cells_failed": self.cells_failed,
                "elapsed": self.elapsed_formatted(),
                "errors": [
                    {"cell": e.index + 1, "type": e.error_type, "message": e.error_message}
                    for e in errors
                ],
            }

    def reset(self) -> None:
        """Reset session counters (used by /newchat command)."""
        with self._lock:
            self.cells_completed = 0
            self.cells_failed = 0
            self.cell_history.clear()
            self.start_time = time.time()
            self.stop_requested = False
            self.is_training = False
