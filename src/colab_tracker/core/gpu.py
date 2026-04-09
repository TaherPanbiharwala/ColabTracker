import logging
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("colab_tracker")


@dataclass
class GPUStats:
    name: str
    memory_used_mb: int
    memory_total_mb: int
    utilization_pct: int

    @property
    def memory_used_formatted(self) -> str:
        return f"{self.memory_used_mb / 1024:.1f}/{self.memory_total_mb / 1024:.1f} GB"

    @property
    def memory_pct(self) -> int:
        if self.memory_total_mb == 0:
            return 0
        return int(self.memory_used_mb / self.memory_total_mb * 100)


def get_gpu_stats() -> Optional[GPUStats]:
    """Get GPU memory and utilization via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return None

        parts = [p.strip() for p in result.stdout.strip().split(",")]
        if len(parts) < 4:
            return None

        return GPUStats(
            name=parts[0],
            memory_used_mb=int(parts[1]),
            memory_total_mb=int(parts[2]),
            utilization_pct=int(parts[3]),
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError, IndexError):
        return None


def disconnect_gpu() -> bool:
    """
    Release GPU runtime to save compute units.
    Returns True if disconnect was successful.
    """
    try:
        from google.colab import runtime  # type: ignore[import]

        runtime.unassign()
        return True
    except ImportError:
        logger.warning("[ColabTracker] Not running in Colab — cannot disconnect GPU")
        return False
    except Exception as e:
        logger.warning(f"[ColabTracker] GPU disconnect failed: {e}")
        return False


class GPUMonitor:
    """Background thread that monitors GPU stats periodically."""

    def __init__(self, state: Any, interval: int = 30) -> None:
        self.state = state
        self.interval = interval
        self.latest_stats: Optional[GPUStats] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        # Prime latest_stats synchronously once so the first get_stats()
        # call (often the startup notification) returns a value without
        # waiting the full monitor interval. After this, the background
        # thread refreshes it every `interval` seconds.
        self.latest_stats = get_gpu_stats()
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()

    def _monitor_loop(self) -> None:
        while not self.state.shutdown_event.is_set():
            self.latest_stats = get_gpu_stats()
            self.state.shutdown_event.wait(timeout=self.interval)

    def get_stats(self) -> Optional[GPUStats]:
        """Get most recent GPU stats (non-blocking).

        Returns ``None`` if the background monitor hasn't populated
        ``latest_stats`` yet. We deliberately do NOT fall back to calling
        ``get_gpu_stats()`` inline — that runs ``nvidia-smi`` with a 5s
        timeout and can stall hot paths (Telegram handler threads).
        """
        return self.latest_stats
