"""

ColabGuard — Phase 0 Proof of Concept
======================================
Paste this into the first cell of any Google Colab notebook.

Setup:
  1. Create a Telegram bot via @BotFather → copy the bot token
  2. Send /start to your bot, then get your chat ID via @userinfobot
  3. In Colab: Runtime → Secrets → add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID
  4. Run this cell — you'll get a Telegram message confirming it's active
"""


# ── Imports ──────────────────────────────────────────────────────────────────

import atexit
import io
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback as tb_module
import _thread
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    import requests
except ImportError:
    # Colab always has requests, but handle gracefully outside Colab
    requests = None  # type: ignore[assignment]

# ── Configuration ────────────────────────────────────────────────────────────

logger = logging.getLogger("colabguard")
logger.setLevel(logging.WARNING)
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[ColabGuard] %(message)s"))
    logger.addHandler(_handler)

TELEGRAM_API = "https://api.telegram.org/bot{token}/{method}"
UPDATE_RATE_LIMIT = 60       # seconds between training update messages
ANOMALY_SPIKE_FACTOR = 5.0   # loss spike threshold multiplier
GPU_DISCONNECT_DELAY = 5     # seconds before GPU disconnect

# Module-level credentials (set during ColabGuard.__init__)
_BOT_TOKEN: Optional[str] = None
_CHAT_ID: Optional[str] = None


def get_secret(key: str) -> Optional[str]:
    """Read from Colab Secrets first, fall back to env vars."""
    try:
        from google.colab import userdata
        return userdata.get(key)
    except Exception:
        return os.environ.get(key)


# ── Telegram Helpers ─────────────────────────────────────────────────────────

def escape_html(text: str) -> str:
    """Escape <, >, & for Telegram HTML parse mode."""
    # & must be replaced first, otherwise &lt; becomes &amp;lt;
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def truncate_message(text: str, max_len: int = 4096) -> str:
    """Truncate to fit Telegram's limit, keeping head and tail."""
    if len(text) <= max_len:
        return text
    head = 1500
    tail = 1500
    sep = "\n\n... [truncated] ...\n\n"
    return text[:head] + sep + text[-(tail):]


def send_telegram(text: str, reply_markup: Optional[Dict] = None) -> bool:
    """Send HTML message to Telegram. Returns True on success."""
    if requests is None:
        logger.warning("requests library not available")
        return False
    if not _BOT_TOKEN or not _CHAT_ID:
        logger.warning("Telegram credentials not configured — skipping notification")
        return False
    try:
        text = truncate_message(text)
        payload: Dict[str, Any] = {
            "chat_id": _CHAT_ID,
            "text": text,
            "parse_mode": "HTML",
        }
        if reply_markup is not None:
            # Pass as dict — requests.post(json=...) handles serialization
            payload["reply_markup"] = reply_markup
        url = TELEGRAM_API.format(token=_BOT_TOKEN, method="sendMessage")
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        return True
    except Exception as e:
        logger.warning(f"Telegram send failed: {e}")
        return False


# ── GPU Helpers ──────────────────────────────────────────────────────────────

def get_gpu_info() -> Optional[Dict[str, str]]:
    """Parse nvidia-smi output for GPU stats. Returns None if no GPU."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return None
        parts = [p.strip() for p in result.stdout.strip().split(",")]
        if len(parts) < 5:
            return None
        return {
            "name": parts[0],
            "memory_used": parts[1],
            "memory_total": parts[2],
            "gpu_util": parts[3],
            "temperature": parts[4],
        }
    except Exception:
        return None


def disconnect_gpu() -> None:
    """Disconnect GPU after a delay. Runs in a daemon thread."""
    def _delayed_disconnect() -> None:
        time.sleep(GPU_DISCONNECT_DELAY)
        try:
            send_telegram("\u2705 GPU runtime disconnected. Goodbye!")
            from google.colab import runtime
            runtime.unassign()
        except Exception as e:
            logger.warning(f"GPU disconnect failed: {e}")
            send_telegram(f"\u26a0\ufe0f Could not disconnect GPU: {e}")

    t = threading.Thread(target=_delayed_disconnect, daemon=True)
    t.start()


# ── Stdout Capture ───────────────────────────────────────────────────────────

class _TeeWriter:
    """Write to both the original stdout and a capture buffer."""

    def __init__(self, original: Any, capture: io.StringIO) -> None:
        self._original = original
        self._capture = capture

    def write(self, text: str) -> int:
        self._original.write(text)
        self._capture.write(text)
        return len(text)

    def flush(self) -> None:
        self._original.flush()

    def __getattr__(self, name: str) -> Any:
        # Delegate isatty(), encoding, fileno(), etc. to original
        return getattr(self._original, name)


# ── Training Metrics ─────────────────────────────────────────────────────────

@dataclass
class TrainingMetrics:
    epoch: Optional[int] = None
    total_epochs: Optional[int] = None
    loss: Optional[float] = None
    val_loss: Optional[float] = None
    accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None


# Compiled patterns — tried in order, most specific first
_KERAS_PATTERN = re.compile(
    r"Epoch\s+(\d+)/(\d+)"
    r".*?loss:\s*([\d.]+)"
    r"(?:.*?accuracy:\s*([\d.]+))?"
    r"(?:.*?val_loss:\s*([\d.]+))?"
    r"(?:.*?val_accuracy:\s*([\d.]+))?",
    re.DOTALL,
)

_HF_PATTERN = re.compile(
    r"\{\s*'loss':\s*([\d.]+).*?'epoch':\s*([\d.]+)"
)

_GENERIC_PATTERN = re.compile(
    r"[Ee]poch\s*[\[:]?\s*(\d+)(?:\s*/\s*(\d+))?"
    r".*?[Ll]oss\s*[=:]\s*([\d.]+)"
    r"(?:.*?[Aa]cc(?:uracy)?\s*[=:]\s*([\d.]+))?"
)


def parse_training_metrics(text: str) -> Optional[TrainingMetrics]:
    """Extract training metrics from cell stdout. Returns last match found."""
    if not text:
        return None

    # Search all lines — for multi-epoch output, we want the LAST match
    last_metrics: Optional[TrainingMetrics] = None

    for line in text.splitlines():
        # Try Keras: "Epoch 3/10 ... loss: 0.456 - accuracy: 0.89"
        m = _KERAS_PATTERN.search(line)
        if m:
            last_metrics = TrainingMetrics(
                epoch=int(m.group(1)),
                total_epochs=int(m.group(2)),
                loss=float(m.group(3)),
                accuracy=float(m.group(4)) if m.group(4) else None,
                val_loss=float(m.group(5)) if m.group(5) else None,
                val_accuracy=float(m.group(6)) if m.group(6) else None,
            )
            continue

        # Try HuggingFace: {'loss': 0.456, ..., 'epoch': 3.0}
        m = _HF_PATTERN.search(line)
        if m:
            last_metrics = TrainingMetrics(
                loss=float(m.group(1)),
                epoch=int(float(m.group(2))),
            )
            continue

        # Try generic: "Epoch [3/10] Loss: 0.456" or "Epoch: 3, loss = 0.456"
        m = _GENERIC_PATTERN.search(line)
        if m:
            last_metrics = TrainingMetrics(
                epoch=int(m.group(1)),
                total_epochs=int(m.group(2)) if m.group(2) else None,
                loss=float(m.group(3)),
                accuracy=float(m.group(4)) if m.group(4) else None,
            )

    return last_metrics


def check_anomaly(
    loss_history: List[float], current_loss: float
) -> Optional[str]:
    """Check for NaN/Inf or loss spikes. Returns alert message or None."""
    if math.isnan(current_loss) or math.isinf(current_loss):
        return f"Loss is {current_loss}! Training may be diverging."

    if len(loss_history) >= 3:
        window = loss_history[-5:]
        recent_mean = sum(window) / len(window)
        if recent_mean > 0 and current_loss > ANOMALY_SPIKE_FACTOR * recent_mean:
            ratio = current_loss / recent_mean
            return (
                f"Loss spike detected: {current_loss:.4f} "
                f"({ratio:.1f}x recent average {recent_mean:.4f})"
            )

    return None


# ── Telegram Command Polling ─────────────────────────────────────────────────

def _answer_callback(callback_query_id: str) -> None:
    """Answer a callback query to dismiss Telegram's loading indicator."""
    try:
        url = TELEGRAM_API.format(token=_BOT_TOKEN, method="answerCallbackQuery")
        requests.post(
            url, json={"callback_query_id": callback_query_id}, timeout=5
        )
    except Exception:
        pass


def _format_elapsed(seconds: float) -> str:
    """Format seconds into a human-readable duration string."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m}m"
    if m > 0:
        return f"{m}m {s}s"
    return f"{s}s"


def _send_status(guard: "ColabGuard") -> None:
    """Send /status response to Telegram."""
    status = guard.status()
    gpu = get_gpu_info()
    if gpu is None:
        gpu_line = "No GPU detected"
    else:
        gpu_line = (
            f"{gpu['name']} | {gpu['memory_used']}/{gpu['memory_total']} MB "
            f"| {gpu['gpu_util']}% util | {gpu['temperature']}\u00b0C"
        )

    elapsed = _format_elapsed(time.time() - guard.start_time)
    msg = (
        f"\U0001f4cb <b>ColabGuard Status</b>\n\n"
        f"Notebook: running\n"
        f"Cells completed: {status['cells_run']}\n"
        f"Errors: {status['errors']}\n"
        f"Elapsed: {elapsed}\n"
        f"GPU: {escape_html(gpu_line)}\n"
    )
    if status.get("last_loss") is not None:
        msg += f"Last loss: {status['last_loss']:.4f}\n"
    if status.get("last_epoch") is not None:
        epoch_str = str(status["last_epoch"])
        if status.get("total_epochs"):
            epoch_str += f"/{status['total_epochs']}"
        msg += f"Training: Epoch {epoch_str}\n"

    send_telegram(msg)


def _send_summary(guard: "ColabGuard") -> None:
    """Send session summary to Telegram."""
    elapsed = _format_elapsed(time.time() - guard.start_time)
    successful = guard.cells_run - guard.error_count
    msg = (
        f"\U0001f4ca <b>Session Summary</b>\n\n"
        f"Total cells: {guard.cells_run}\n"
        f"Successful: {successful} | Failed: {guard.error_count}\n"
        f"Duration: {elapsed}\n"
    )
    if guard.loss_history:
        msg += (
            f"\nTraining detected: Yes\n"
            f"Final loss: {guard.loss_history[-1]:.4f}\n"
            f"Best loss: {min(guard.loss_history):.4f}\n"
            f"Epochs tracked: {len(guard.loss_history)}\n"
        )
    else:
        msg += "\nTraining detected: No\n"

    if guard.error_log:
        msg += "\n<b>Errors:</b>\n"
        for i, err in enumerate(guard.error_log[-5:], 1):
            msg += f"  {i}. {escape_html(err)}\n"

    send_telegram(msg)


def handle_update(update: Dict, guard: "ColabGuard") -> None:
    """Dispatch a single Telegram update (command or callback query)."""
    try:
        # Handle callback queries (inline keyboard button presses)
        if "callback_query" in update:
            cb = update["callback_query"]
            data = cb.get("data", "")
            cb_id = cb.get("id", "")
            _answer_callback(cb_id)

            if data == "kill":
                send_telegram(
                    "\U0001f50c Disconnecting GPU in "
                    f"{GPU_DISCONNECT_DELAY} seconds..."
                )
                disconnect_gpu()
            elif data == "summary":
                _send_summary(guard)
            # "cancel" — just answering the callback is enough
            return

        # Handle text commands
        msg = update.get("message", {})
        text = msg.get("text", "")

        if text.startswith("/status"):
            _send_status(guard)
        elif text.startswith("/stop"):
            guard.stop_requested = True
            send_telegram(
                "\u23f9 Stop requested. Interrupting current cell..."
            )
            try:
                _thread.interrupt_main()
            except Exception:
                pass
        elif text.startswith("/kill"):
            send_telegram(
                "\u26a0\ufe0f Disconnect GPU? This is immediate and irreversible.",
                reply_markup={
                    "inline_keyboard": [
                        [
                            {"text": "Yes, disconnect", "callback_data": "kill"},
                            {"text": "Cancel", "callback_data": "cancel"},
                        ]
                    ]
                },
            )
    except Exception as e:
        logger.warning(f"Error handling update: {e}")


def poll_telegram(guard: "ColabGuard") -> None:
    """Long-poll Telegram for updates. Runs in a daemon thread."""
    if requests is None or not _BOT_TOKEN:
        return
    offset = 0
    while not guard._shutdown:
        try:
            url = TELEGRAM_API.format(token=_BOT_TOKEN, method="getUpdates")
            resp = requests.get(
                url,
                params={"offset": offset, "timeout": 3},
                timeout=10,  # HTTP timeout must exceed Telegram long-poll timeout
            )
            if resp.status_code != 200:
                time.sleep(5)
                continue
            data = resp.json()
            for update in data.get("result", []):
                update_id = update.get("update_id", 0)
                handle_update(update, guard)
                offset = update_id + 1
        except requests.exceptions.Timeout:
            pass  # Normal for long-polling
        except Exception as e:
            logger.warning(f"Polling error: {e}")
            time.sleep(5)
        time.sleep(1)


# ── ColabGuard Core ──────────────────────────────────────────────────────────

class ColabGuard:
    """Main monitor. Hooks into IPython cell execution lifecycle."""

    def __init__(self) -> None:
        global _BOT_TOKEN, _CHAT_ID

        # Read secrets
        _BOT_TOKEN = get_secret("TELEGRAM_BOT_TOKEN")
        _CHAT_ID = get_secret("TELEGRAM_CHAT_ID")

        if not _BOT_TOKEN or not _CHAT_ID:
            print(
                "[ColabGuard] Telegram credentials not found.\n"
                "  Add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to Colab Secrets\n"
                "  or set them as environment variables.\n"
                "  Monitoring is active but notifications are disabled.",
                file=sys.stderr,
            )

        # ── State ──
        self.start_time: float = time.time()
        self.cells_run: int = 0
        self.error_count: int = 0
        self.error_log: List[str] = []
        self.loss_history: List[float] = []
        self.last_metrics: Optional[TrainingMetrics] = None
        self.last_update_time: float = 0.0
        self.stop_requested: bool = False
        self._shutdown: bool = False
        self._current_cell_source: str = ""
        self._cell_start_time: float = 0.0
        self._stdout_capture: Optional[io.StringIO] = None
        self._original_stdout: Optional[Any] = None
        self._initialized: bool = False

        # ── IPython hooks ──
        try:
            ip = get_ipython()  # type: ignore[name-defined]

            ip.events.register("pre_run_cell", self._on_cell_start)
            ip.events.register("post_run_cell", self._on_cell_complete)

            # Closure for error handler — set_custom_exc rebinds the handler
            # as a method on the shell, so the first arg becomes the shell
            # instance, NOT our ColabGuard. We capture self via closure.
            guard_self = self

            def _error_handler(
                shell: Any,
                etype: type,
                evalue: BaseException,
                tb: Any,
                tb_offset: Optional[int] = None,
            ) -> None:
                try:
                    guard_self.error_count += 1
                    tb_lines = tb_module.format_exception(etype, evalue, tb)
                    tb_text = "".join(tb_lines)
                    error_name = etype.__name__ if etype else "Unknown"
                    error_msg = str(evalue) if evalue else ""
                    guard_self.error_log.append(f"{error_name}: {error_msg}")

                    cell_num = guard_self.cells_run + 1
                    msg = (
                        f"\U0001f534 <b>Error in cell {cell_num}</b>\n\n"
                        f"<b>{escape_html(error_name)}</b>: "
                        f"{escape_html(error_msg)}\n\n"
                        f"<pre>{escape_html(truncate_message(tb_text, 3000))}"
                        f"</pre>"
                    )
                    send_telegram(msg)
                except Exception as e:
                    logger.warning(f"Error handler failed: {e}")

                # Display the error in the notebook normally.
                # set_custom_exc replaces IPython's default handler, so we
                # must explicitly call showtraceback to show the error.
                try:
                    shell.showtraceback(
                        (etype, evalue, tb), tb_offset=tb_offset
                    )
                except Exception:
                    pass

            ip.set_custom_exc((Exception,), _error_handler)
            self._initialized = True
        except Exception as e:
            logger.warning(f"IPython hooks not available: {e}")
            self._initialized = False

        # ── atexit ──
        atexit.register(self._on_exit)

        # ── Start polling thread ──
        if _BOT_TOKEN and _CHAT_ID:
            self._poll_thread = threading.Thread(
                target=poll_telegram, args=(self,), daemon=True
            )
            self._poll_thread.start()

        # ── Startup notification ──
        gpu = get_gpu_info()
        if gpu is None:
            gpu_line = "No GPU detected"
        else:
            gpu_line = (
                f"{gpu['name']} "
                f"({gpu['memory_used']}/{gpu['memory_total']} MB)"
            )

        send_telegram(
            f"\U0001f7e2 <b>ColabGuard active</b>\n\n"
            f"GPU: {escape_html(gpu_line)}\n"
            f"Commands: /status /stop /kill"
        )

    # ── Cell Lifecycle Hooks ──

    def _on_cell_start(self, info: Any) -> None:
        """Called before each cell execution."""
        try:
            self._cell_start_time = time.time()
            self._current_cell_source = getattr(info, "raw_cell", "")
            # Reset stop flag so previous /stop doesn't affect new cells
            self.stop_requested = False
            # Start stdout capture
            self._stdout_capture = io.StringIO()
            self._original_stdout = sys.stdout
            sys.stdout = _TeeWriter(self._original_stdout, self._stdout_capture)
        except Exception as e:
            logger.warning(f"pre_run_cell hook error: {e}")

    def _on_cell_complete(self, result: Any) -> None:
        """Called after each cell execution."""
        try:
            # ALWAYS restore stdout first
            captured_text = ""
            if self._stdout_capture is not None:
                captured_text = self._stdout_capture.getvalue()
                self._stdout_capture = None
            if self._original_stdout is not None:
                sys.stdout = self._original_stdout
                self._original_stdout = None

            self.cells_run += 1

            # Parse training metrics from captured output
            metrics = parse_training_metrics(captured_text)
            if metrics is not None:
                self.last_metrics = metrics
                anomaly_sent = False

                if metrics.loss is not None:
                    self.loss_history.append(metrics.loss)

                    # Check for anomalies (sent immediately, not rate-limited)
                    anomaly = check_anomaly(self.loss_history, metrics.loss)
                    if anomaly is not None:
                        send_telegram(
                            f"\u26a0\ufe0f <b>Training anomaly detected</b>"
                            f"\n\n{escape_html(anomaly)}",
                            reply_markup={
                                "inline_keyboard": [
                                    [
                                        {
                                            "text": "\u23f9 Stop training",
                                            "callback_data": "kill",
                                        },
                                        {
                                            "text": "\u25b6 Continue",
                                            "callback_data": "cancel",
                                        },
                                    ]
                                ]
                            },
                        )
                        anomaly_sent = True

                # Rate-limited training update (skip if anomaly was just sent)
                if not anomaly_sent:
                    now = time.time()
                    if now - self.last_update_time >= UPDATE_RATE_LIMIT:
                        self._send_training_update(metrics)
                        self.last_update_time = now

        except Exception as e:
            logger.warning(f"post_run_cell hook error: {e}")

    def _send_training_update(self, metrics: TrainingMetrics) -> None:
        """Format and send a training progress message."""
        parts: List[str] = []

        if metrics.epoch is not None:
            epoch_str = str(metrics.epoch)
            if metrics.total_epochs:
                pct = int(100 * metrics.epoch / metrics.total_epochs)
                epoch_str += f"/{metrics.total_epochs} ({pct}%)"
            parts.append(f"Epoch: {epoch_str}")

        if metrics.loss is not None:
            arrow = ""
            if len(self.loss_history) >= 2:
                arrow = " \u2193" if metrics.loss < self.loss_history[-2] else " \u2191"
            parts.append(f"Loss: {metrics.loss:.4f}{arrow}")

        if metrics.accuracy is not None:
            parts.append(f"Accuracy: {metrics.accuracy:.4f}")

        if metrics.val_loss is not None:
            parts.append(f"Val loss: {metrics.val_loss:.4f}")

        gpu = get_gpu_info()
        if gpu:
            parts.append(
                f"GPU: {gpu['memory_used']}/{gpu['memory_total']} MB "
                f"({gpu['gpu_util']}% util)"
            )

        elapsed = time.time() - self.start_time
        parts.append(f"Elapsed: {_format_elapsed(elapsed)}")

        if (
            metrics.epoch
            and metrics.total_epochs
            and metrics.epoch > 0
        ):
            per_epoch = elapsed / metrics.epoch
            remaining = per_epoch * (metrics.total_epochs - metrics.epoch)
            parts.append(f"ETA: ~{_format_elapsed(remaining)}")

        msg = "\U0001f4ca <b>Training progress</b>\n\n" + "\n".join(parts)
        send_telegram(msg)

    # ── Exit Handler ──

    def _on_exit(self) -> None:
        """Called on process exit or explicit done()."""
        if self._shutdown:
            return  # Already ran
        self._shutdown = True

        elapsed = _format_elapsed(time.time() - self.start_time)
        msg = (
            f"\u2705 <b>Notebook finished</b>\n\n"
            f"Cells run: {self.cells_run} | Errors: {self.error_count}\n"
            f"Duration: {elapsed}\n"
        )

        gpu = get_gpu_info()
        if gpu:
            msg += (
                f"GPU: {gpu['name']} "
                f"({gpu['memory_used']}/{gpu['memory_total']} MB used)\n"
            )

        if self.loss_history:
            msg += f"Final loss: {self.loss_history[-1]:.4f}\n"

        msg += "\nDisconnecting GPU to save compute units..."

        send_telegram(
            msg,
            reply_markup={
                "inline_keyboard": [
                    [
                        {
                            "text": "\U0001f50c Disconnect GPU",
                            "callback_data": "kill",
                        },
                        {
                            "text": "\U0001f4ca Summary",
                            "callback_data": "summary",
                        },
                    ]
                ]
            },
        )

        disconnect_gpu()

    # ── Public Methods ──

    def status(self) -> Dict[str, Any]:
        """Return current monitoring status as a dict."""
        return {
            "cells_run": self.cells_run,
            "errors": self.error_count,
            "uptime_seconds": time.time() - self.start_time,
            "last_loss": (
                self.loss_history[-1] if self.loss_history else None
            ),
            "last_epoch": (
                self.last_metrics.epoch if self.last_metrics else None
            ),
            "total_epochs": (
                self.last_metrics.total_epochs if self.last_metrics else None
            ),
            "stop_requested": self.stop_requested,
        }

    def done(self) -> None:
        """Explicit completion signal. Call from notebook when finished."""
        self._on_exit()

    def log_metrics(
        self,
        epoch: Optional[int] = None,
        loss: Optional[float] = None,
        accuracy: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        """Manually report training metrics (for custom training loops)."""
        try:
            metrics = TrainingMetrics(
                epoch=epoch,
                loss=loss,
                accuracy=accuracy,
                val_loss=kwargs.get("val_loss"),
                val_accuracy=kwargs.get("val_accuracy"),
            )
            self.last_metrics = metrics

            if loss is not None:
                self.loss_history.append(loss)

            now = time.time()
            if now - self.last_update_time >= UPDATE_RATE_LIMIT:
                self._send_training_update(metrics)
                self.last_update_time = now
        except Exception as e:
            logger.warning(f"log_metrics failed: {e}")


# ── Singleton Initialization & Public API ────────────────────────────────────

_guard: Optional[ColabGuard] = None


def _init_guard() -> None:
    """Create the singleton. Safe to call multiple times (idempotent)."""
    global _guard
    if _guard is not None:
        return
    try:
        _guard = ColabGuard()
    except Exception as e:
        print(f"[ColabGuard] Initialization failed: {e}", file=sys.stderr)


def colabguard_done() -> None:
    """Signal notebook completion. Sends notification + disconnects GPU."""
    if _guard is not None:
        _guard.done()


def colabguard_log(
    epoch: Optional[int] = None,
    loss: Optional[float] = None,
    accuracy: Optional[float] = None,
    **kwargs: Any,
) -> None:
    """Report training metrics manually (for custom PyTorch loops)."""
    if _guard is not None:
        _guard.log_metrics(epoch=epoch, loss=loss, accuracy=accuracy, **kwargs)


def colabguard_should_stop() -> bool:
    """Check if user requested stop from Telegram. Use in training loops."""
    if _guard is not None:
        return _guard.stop_requested
    return False


# ── Auto-start on import ──
_init_guard()

if _guard is not None and _guard._initialized:
    print("\u2705 ColabGuard active. Monitoring all cells.")
    print("   Send /status on Telegram to check.")
elif _guard is not None:
    print("\u2705 ColabGuard loaded (IPython hooks not available).")
    print("   Use colabguard_log() to report metrics manually.")
