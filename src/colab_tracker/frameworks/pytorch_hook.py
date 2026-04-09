import contextlib
import logging
import re
import sys
import threading
from typing import Any, Callable, Optional

from colab_tracker.core.tracker import TrainingMetrics

logger = logging.getLogger("colab_tracker")

# Regex patterns for common PyTorch training output formats
# Pattern 1: "Epoch [5/100], Loss: 0.4231, Acc: 87.2%"
_PATTERN_EPOCH = re.compile(
    r"[Ee]poch\s*[\[:(]?\s*(\d+)\s*(?:[/]\s*(\d+))?"
    r".*?[Ll]oss[:\s=]*([0-9.]+)"
    r"(?:.*?[Aa]cc(?:uracy)?[:\s=]*([0-9.]+))?",
    re.IGNORECASE,
)
# Pattern 2: "loss: 0.4231 - accuracy: 0.872 - val_loss: 0.512"
_PATTERN_METRICS = re.compile(
    r"loss[:\s=]*([0-9.]+)"
    r"(?:.*?acc(?:uracy)?[:\s=]*([0-9.]+))?"
    r"(?:.*?val_loss[:\s=]*([0-9.]+))?",
    re.IGNORECASE,
)


class _TeeWriter:
    """
    Wraps sys.stdout to copy all output to both the original stream
    and a line-by-line callback. Used by StdoutMetricParser.
    """

    def __init__(self, original: Any, callback: Callable[[str], None]) -> None:
        self._original = original
        self._callback = callback
        self._buffer = ""

    def write(self, text: str) -> int:
        self._original.write(text)
        # Buffer until newline for line-by-line parsing
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                with contextlib.suppress(Exception):
                    self._callback(line)
        return len(text)

    def flush(self) -> None:
        self._original.flush()

    def __getattr__(self, name: str) -> Any:
        # Proxy all other attributes (encoding, fileno, isatty, etc.) to original
        return getattr(self._original, name)


class StdoutMetricParser:
    """
    Background interceptor that parses stdout for training metrics.
    Used for vanilla PyTorch training loops that print to console.
    """

    def __init__(self, tracker: Any, state: Any) -> None:
        self.tracker = tracker
        self.state = state
        self._original_stdout: Any = None
        self._active: bool = False
        # Serializes start/stop so two concurrent callers can't both wrap
        # sys.stdout, which would orphan the first _TeeWriter and leak the
        # real stdout forever.
        self._lifecycle_lock = threading.Lock()

    def start(self) -> None:
        """Install stdout interceptor."""
        with self._lifecycle_lock:
            if self._active:
                return
            self._active = True
            self._original_stdout = sys.stdout
            sys.stdout = _TeeWriter(self._original_stdout, self._on_line)
            logger.debug("[ColabTracker] PyTorch stdout parser active")

    def stop(self) -> None:
        """Restore original stdout. Guard against double-call."""
        with self._lifecycle_lock:
            if not self._active:
                return
            self._active = False
            if self._original_stdout is not None:
                sys.stdout = self._original_stdout
                self._original_stdout = None
            logger.debug("[ColabTracker] PyTorch stdout parser stopped")

    def _on_line(self, text: str) -> None:
        """Called for each complete line written to stdout."""
        if not self._active:
            return
        metrics = self._parse_line(text)
        if metrics:
            with contextlib.suppress(Exception):
                self.tracker.report(metrics)

    def _parse_line(self, line: str) -> Optional[TrainingMetrics]:
        """Try to extract training metrics from a single line of output."""
        # Try epoch pattern first (more specific)
        m = _PATTERN_EPOCH.search(line)
        if m:
            g = m.groups()
            try:
                epoch = int(g[0]) if g[0] else None
                total = int(g[1]) if g[1] else None
                loss = float(g[2]) if g[2] else None
                acc = float(g[3]) if g[3] else None
                if loss is not None:
                    return TrainingMetrics(
                        epoch=epoch, total_epochs=total, loss=loss, accuracy=acc
                    )
            except (ValueError, TypeError):
                pass

        # Try generic loss/accuracy pattern
        m = _PATTERN_METRICS.search(line)
        if m:
            g = m.groups()
            try:
                loss = float(g[0]) if g[0] else None
                acc = float(g[1]) if g[1] else None
                val_loss = float(g[2]) if g[2] else None
                if loss is not None:
                    return TrainingMetrics(loss=loss, accuracy=acc, val_loss=val_loss)
            except (ValueError, TypeError):
                pass

        return None


def install_pytorch_hook(tracker: Any) -> None:
    """Install stdout parser for vanilla PyTorch training loops."""
    import colab_tracker.frameworks as fw

    if "pytorch_stdout_parser" in fw._patches_applied:
        return

    parser = StdoutMetricParser(tracker, tracker.state)
    parser.start()

    # Store parser instance so remove_hooks() can call .stop()
    fw._patches_applied["pytorch_stdout_parser"] = parser
    logger.debug("[ColabTracker] PyTorch stdout parser installed")
