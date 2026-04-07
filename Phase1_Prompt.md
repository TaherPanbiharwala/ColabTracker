# ColabTracker — Phase 1 Prompt
## Core monitoring + Telegram MVP (Week 1-2)
## Copy this entire prompt into Claude Code

---

## Context

I'm building ColabTracker, an open-source Python package that monitors Google Colab notebooks from inside the runtime. Read the CLAUDE.md file in the project root for full architecture context.

Phase 0 (single-file POC) is complete and validated — IPython hooks work, Telegram notifications arrive, GPU disconnect works. Phase 1 turns the POC into a properly structured, pip-installable Python package.

## What Phase 1 delivers

After Phase 1, a student can do:

```python
!pip install colab-tracker
import colab_tracker

colab_tracker.start()
```

And get:
- Telegram notifications on cell completion, errors, and notebook finish
- GPU auto-disconnect on completion to save compute units
- Background GPU/RAM monitoring
- Telegram bot with `/start`, `/status`, `/stop`, `/kill`, `/help` commands
- Inline keyboard buttons on notifications (Disconnect GPU, View Summary)
- Proper message formatting with HTML + message splitting for long tracebacks
- Secrets read from Colab Secrets panel (encrypted, no hardcoding)
- Configurable settings (auto_disconnect, disconnect_delay, debug mode)

Phase 1 does NOT include: training metrics tracker, anomaly detection, AI patching, error classification, provider system. Those come in Phases 2-3.

---

## Project scaffolding

First, create the full project structure. The package uses the `src/` layout with `pyproject.toml` (no setup.py).

### Directory structure to create

```
colab-tracker/
├── src/
│   └── colab_tracker/
│       ├── __init__.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── monitor.py
│       │   ├── completion.py
│       │   ├── gpu.py
│       │   └── state.py
│       ├── notifications/
│       │   ├── __init__.py
│       │   ├── bot.py
│       │   ├── notify.py
│       │   ├── formatters.py
│       │   └── handlers.py
│       └── config/
│           ├── __init__.py
│           ├── settings.py
│           └── secrets.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_monitor.py
│   ├── test_completion.py
│   ├── test_gpu.py
│   ├── test_formatters.py
│   ├── test_bot.py
│   └── test_state.py
├── examples/
│   └── quickstart.ipynb
├── pyproject.toml
├── README.md
├── LICENSE
├── CLAUDE.md
└── .gitignore
```

### pyproject.toml

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "colab-tracker"
version = "0.1.0"
description = "Monitor Colab notebooks, get Telegram alerts, auto-fix errors with AI"
readme = "README.md"
license = "MIT"
requires-python = ">=3.9"
authors = [{ name = "YOUR_NAME" }]
keywords = ["colab", "jupyter", "monitoring", "telegram", "gpu"]
classifiers = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Education",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]

dependencies = [
    "python-telegram-bot>=22.0",
    "httpx>=0.27.0",
    "pydantic>=2.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "pytest-asyncio>=0.23", "ruff>=0.4", "mypy>=1.10"]

[project.urls]
Homepage = "https://github.com/YOUR_USERNAME/colab-tracker"
Repository = "https://github.com/YOUR_USERNAME/colab-tracker"
Issues = "https://github.com/YOUR_USERNAME/colab-tracker/issues"

[tool.hatch.build.targets.wheel]
packages = ["src/colab_tracker"]

[tool.ruff]
line-length = 100
target-version = "py39"

[tool.ruff.lint]
select = ["E", "F", "I", "W", "UP", "B", "SIM"]

[tool.mypy]
python_version = "3.9"
warn_return_any = true
warn_unused_configs = true

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
```

### .gitignore

```
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
.eggs/
*.egg
.mypy_cache/
.ruff_cache/
.pytest_cache/
.venv/
venv/
*.env
.env
```

### LICENSE

MIT License. Standard text with current year and author name.

---

## File-by-file specifications

### `src/colab_tracker/__init__.py`

This is the public API. Users only interact with functions exported from here.

```python
"""
colab-tracker — Monitor your Colab notebooks from your phone.

Usage:
    !pip install colab-tracker
    import colab_tracker
    colab_tracker.start()
"""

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
    provider: str = None,
    mode: str = "notify",
    metrics_interval: int = 5,
    anomaly_detection: bool = True,
    **kwargs,
):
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
    
    # Import here to avoid circular imports
    from colab_tracker.core.monitor import ColabMonitor
    
    _tracker_instance = ColabMonitor(settings)
    _tracker_instance.activate()


def stop():
    """Stop monitoring, cleanup threads, restore hooks."""
    global _tracker_instance
    if _tracker_instance is not None:
        _tracker_instance.deactivate()
        _tracker_instance = None


def done():
    """Signal notebook completion. Sends notification + disconnects GPU."""
    if _tracker_instance is not None:
        _tracker_instance.mark_complete()
```

**Key decisions:**
- Accept Phase 2/3 params now but ignore them — this prevents breaking changes when those phases are added
- Module-level singleton prevents double-initialization
- Imports inside `start()` to avoid import-time side effects

---

### `src/colab_tracker/config/settings.py`

Pydantic settings model. Single source of truth for all configuration.

```python
from pydantic import BaseModel, Field
from typing import Optional


class ColabTrackerSettings(BaseModel):
    """All ColabTracker configuration in one place."""
    
    # Telegram
    telegram_token: Optional[str] = None
    telegram_chat_id: Optional[str] = None
    
    # GPU management
    auto_disconnect: bool = True
    disconnect_delay: int = Field(default=30, ge=0, le=300)
    
    # Monitoring
    idle_timeout: int = Field(default=60, ge=10, le=600)
    
    # Debug
    debug: bool = False
    
    class Config:
        extra = "ignore"  # ignore unknown fields (future-proofing)
```

No need for complex env var loading here — secrets.py handles that separately.

---

### `src/colab_tracker/config/secrets.py`

Reads API keys from Colab Secrets first, falls back to environment variables.

```python
import os
import logging
from typing import Optional

logger = logging.getLogger("colab_tracker")


def get_secret(key: str) -> Optional[str]:
    """
    Read a secret value. Priority:
    1. Google Colab Secrets (userdata)
    2. Environment variable
    3. None
    """
    # Try Colab Secrets first
    try:
        from google.colab import userdata
        value = userdata.get(key)
        if value:
            return value
    except (ImportError, ModuleNotFoundError):
        # Not running in Colab
        pass
    except Exception as e:
        logger.debug(f"[ColabTracker] Colab secret '{key}' not found: {e}")
    
    # Fall back to environment variable
    return os.environ.get(key)


def require_secret(key: str) -> str:
    """Read a secret, raise clear error if missing."""
    value = get_secret(key)
    if not value:
        raise ValueError(
            f"[ColabTracker] Required secret '{key}' not found.\n"
            f"Add it to Colab Secrets (key icon in left sidebar) or set it as an environment variable.\n"
            f"See: https://github.com/YOUR_USERNAME/colab-tracker#setup"
        )
    return value
```

**Important:** The error message must be extremely clear because the target audience is students who may not know what environment variables are. Point them to Colab Secrets specifically.

---

### `src/colab_tracker/core/state.py`

Thread-safe shared state singleton. All components read/write through this.

```python
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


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
    
    def __init__(self):
        self._lock = threading.Lock()
        
        # Cell tracking
        self.cells_completed: int = 0
        self.cells_failed: int = 0
        self.cell_history: List[CellRecord] = []
        
        # Current cell
        self.current_cell_source: str = ""
        self.current_cell_start: float = 0.0
        self.is_executing: bool = False
        
        # Session
        self.start_time: float = time.time()
        self.is_active: bool = True
        self.is_complete: bool = False
        
        # Control
        self.stop_requested: bool = False
        
        # Threads
        self.shutdown_event: threading.Event = threading.Event()
    
    def record_cell_start(self, source: str):
        with self._lock:
            self.current_cell_source = source
            self.current_cell_start = time.time()
            self.is_executing = True
    
    def record_cell_complete(self, success: bool, error_type: str = None, 
                              error_message: str = None):
        with self._lock:
            duration = time.time() - self.current_cell_start
            record = CellRecord(
                index=self.cells_completed + self.cells_failed,
                source=self.current_cell_source[:500],  # truncate source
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
    
    def elapsed_seconds(self) -> float:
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
    
    def get_summary(self) -> Dict[str, Any]:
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
```

**Key decisions:**
- Thread lock protects all mutations (Telegram polling thread + main thread access simultaneously)
- Cell source is truncated to 500 chars in history (memory safety for long notebooks)
- `shutdown_event` is used by all background threads to know when to stop
- `CellRecord` stores just enough for summary, not full tracebacks (those go directly to Telegram)

---

### `src/colab_tracker/core/gpu.py`

GPU monitoring and runtime disconnect.

```python
import subprocess
import logging
import threading
from typing import Optional
from dataclasses import dataclass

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
        from google.colab import runtime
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
    
    def __init__(self, state, interval: int = 30):
        self.state = state
        self.interval = interval
        self.latest_stats: Optional[GPUStats] = None
        self._thread: Optional[threading.Thread] = None
    
    def start(self):
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
    
    def _monitor_loop(self):
        while not self.state.shutdown_event.is_set():
            self.latest_stats = get_gpu_stats()
            self.state.shutdown_event.wait(timeout=self.interval)
    
    def get_stats(self) -> Optional[GPUStats]:
        """Get most recent GPU stats (non-blocking)."""
        if self.latest_stats is None:
            self.latest_stats = get_gpu_stats()
        return self.latest_stats
```

**Key decisions:**
- `GPUMonitor` runs in a background thread, checking every 30 seconds
- `get_stats()` is non-blocking — returns cached result from last check
- Uses `state.shutdown_event.wait(timeout=N)` instead of `time.sleep(N)` — this means the thread wakes up instantly when ColabTracker shuts down instead of blocking for up to 30 seconds
- `disconnect_gpu()` is a standalone function (not method) so it can be called from atexit handlers

---

### `src/colab_tracker/core/completion.py`

Detects when the notebook has finished running.

```python
import atexit
import threading
import logging
from typing import Callable, Optional

logger = logging.getLogger("colab_tracker")


class CompletionDetector:
    """
    Detects when a notebook has finished running.
    
    Uses three strategies:
    1. atexit handler — fires when Python process exits normally
    2. Idle timeout — if no cell runs for N seconds after last cell completes
    3. Explicit — user calls colab_tracker.done()
    """
    
    def __init__(self, state, on_complete: Callable, idle_timeout: int = 60):
        self.state = state
        self.on_complete = on_complete
        self.idle_timeout = idle_timeout
        self._timer: Optional[threading.Timer] = None
        self._completed = False
        
        atexit.register(self._on_atexit)
    
    def cell_finished(self):
        """Called after each cell completes. Resets the idle timer."""
        self._cancel_timer()
        if self.idle_timeout > 0:
            self._timer = threading.Timer(self.idle_timeout, self._on_idle_timeout)
            self._timer.daemon = True
            self._timer.start()
    
    def mark_complete(self):
        """Explicit completion signal from user."""
        self._trigger_complete("explicit")
    
    def _on_idle_timeout(self):
        if not self.state.is_executing:
            self._trigger_complete("idle_timeout")
    
    def _on_atexit(self):
        self._trigger_complete("process_exit")
    
    def _trigger_complete(self, reason: str):
        """Fire the completion callback exactly once."""
        if self._completed:
            return
        self._completed = True
        self._cancel_timer()
        
        logger.debug(f"[ColabTracker] Completion detected: {reason}")
        try:
            self.on_complete(reason)
        except Exception as e:
            logger.warning(f"[ColabTracker] Completion handler error: {e}")
    
    def _cancel_timer(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
    
    def cleanup(self):
        self._cancel_timer()
        try:
            atexit.unregister(self._on_atexit)
        except Exception:
            pass
```

---

### `src/colab_tracker/notifications/formatters.py`

HTML formatting and message splitting for Telegram.

```python
import html
from typing import List


def escape(text: str) -> str:
    """Escape text for Telegram HTML mode."""
    return html.escape(str(text))


def code_block(text: str) -> str:
    return f"<pre>{escape(text)}</pre>"


def bold(text: str) -> str:
    return f"<b>{escape(text)}</b>"


def truncate_traceback(tb_text: str, max_length: int = 2500) -> str:
    """Truncate keeping first and last portions. Preserves error type at end."""
    if len(tb_text) <= max_length:
        return tb_text
    half = max_length // 2
    return tb_text[:half] + "\n\n... (truncated) ...\n\n" + tb_text[-half:]


def split_message(text: str, max_length: int = 4096) -> List[str]:
    """Split a message into chunks that fit Telegram's limit."""
    if len(text) <= max_length:
        return [text]
    
    chunks = []
    while text:
        if len(text) <= max_length:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, max_length)
        if split_at == -1 or split_at < max_length // 2:
            split_at = max_length
        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    return chunks


def format_error_notification(
    cell_index: int, error_type: str, error_message: str, traceback_text: str,
) -> str:
    tb_escaped = escape(truncate_traceback(traceback_text))
    return (
        f"🔴 <b>Error in cell {cell_index}</b>\n"
        f"<b>{escape(error_type)}</b>: {escape(str(error_message)[:200])}\n\n"
        f"<pre>{tb_escaped}</pre>"
    )


def format_completion_notification(
    cells_total: int, cells_failed: int, elapsed: str,
    gpu_name: str = None, gpu_memory: str = None, auto_disconnect: bool = True,
) -> str:
    lines = [
        f"✅ <b>Notebook finished</b>",
        f"Cells: {cells_total} run | Errors: {cells_failed}",
        f"Duration: {elapsed}",
    ]
    if gpu_name:
        gpu_line = f"GPU: {gpu_name}"
        if gpu_memory:
            gpu_line += f" ({gpu_memory})"
        lines.append(gpu_line)
    if auto_disconnect:
        lines.append("\nDisconnecting GPU to save compute units...")
    return "\n".join(lines)


def format_status(
    cells_completed: int, cells_failed: int, elapsed: str, is_executing: bool,
    gpu_name: str = None, gpu_memory: str = None, gpu_util: int = None,
) -> str:
    status = "executing cell" if is_executing else "idle"
    lines = [
        f"📋 <b>ColabTracker status</b>",
        f"State: {status}",
        f"Cells completed: {cells_completed}",
        f"Errors: {cells_failed}",
        f"Elapsed: {elapsed}",
    ]
    if gpu_name:
        gpu_line = f"GPU: {gpu_name}"
        if gpu_memory:
            gpu_line += f" | {gpu_memory}"
        if gpu_util is not None:
            gpu_line += f" | {gpu_util}% util"
        lines.append(gpu_line)
    return "\n".join(lines)


def format_summary(summary: dict) -> str:
    lines = [
        f"📊 <b>Session summary</b>",
        f"Total cells: {summary['cells_total']}",
        f"Successful: {summary['cells_success']} | Failed: {summary['cells_failed']}",
        f"Duration: {summary['elapsed']}",
    ]
    if summary["errors"]:
        lines.append("\n<b>Errors:</b>")
        for err in summary["errors"][:10]:
            lines.append(f"  Cell {err['cell']}: {escape(err['type'] or 'Unknown')}")
    return "\n".join(lines)


def format_startup(gpu_name: str = None, gpu_memory: str = None) -> str:
    lines = [
        "🟢 <b>ColabTracker active</b>",
        "Monitoring all cells.",
    ]
    if gpu_name:
        gpu_line = f"GPU: {gpu_name}"
        if gpu_memory:
            gpu_line += f" ({gpu_memory})"
        lines.append(gpu_line)
    lines.append("\nCommands: /status /stop /kill /help")
    return "\n".join(lines)
```

---

### `src/colab_tracker/notifications/notify.py`

Low-level Telegram message sender using httpx.

```python
import json
import logging
from typing import Optional, Dict, Any, List

import httpx

logger = logging.getLogger("colab_tracker")


class TelegramNotifier:
    """Sends messages to Telegram via Bot API HTTP endpoints."""
    
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.base_url = f"https://api.telegram.org/bot{token}"
        self._client = httpx.Client(timeout=10)
    
    def send_message(
        self, text: str, reply_markup: Optional[Dict[str, Any]] = None, silent: bool = False,
    ) -> bool:
        from colab_tracker.notifications.formatters import split_message
        
        chunks = split_message(text)
        success = True
        
        for i, chunk in enumerate(chunks):
            payload: Dict[str, Any] = {
                "chat_id": self.chat_id,
                "text": chunk,
                "parse_mode": "HTML",
            }
            if silent:
                payload["disable_notification"] = True
            if reply_markup and i == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            
            try:
                resp = self._client.post(f"{self.base_url}/sendMessage", json=payload)
                if resp.status_code != 200:
                    logger.warning(
                        f"[ColabTracker] Telegram API error {resp.status_code}: {resp.text[:200]}"
                    )
                    success = False
            except Exception as e:
                logger.warning(f"[ColabTracker] Telegram send failed: {e}")
                success = False
        return success
    
    def send_photo(self, photo_bytes: bytes, caption: str = "") -> bool:
        """Send a photo (used for training charts in Phase 2)."""
        try:
            resp = self._client.post(
                f"{self.base_url}/sendPhoto",
                data={"chat_id": self.chat_id, "caption": caption, "parse_mode": "HTML"},
                files={"photo": ("chart.png", photo_bytes, "image/png")},
            )
            return resp.status_code == 200
        except Exception as e:
            logger.warning(f"[ColabTracker] Telegram photo send failed: {e}")
            return False
    
    def answer_callback(self, callback_query_id: str, text: str = "") -> bool:
        try:
            resp = self._client.post(
                f"{self.base_url}/answerCallbackQuery",
                json={"callback_query_id": callback_query_id, "text": text},
            )
            return resp.status_code == 200
        except Exception as e:
            logger.warning(f"[ColabTracker] Callback answer failed: {e}")
            return False
    
    def close(self):
        self._client.close()


def build_inline_keyboard(buttons: List[List[Dict[str, str]]]) -> Dict:
    """Build an inline keyboard markup dict."""
    return {"inline_keyboard": buttons}
```

---

### `src/colab_tracker/notifications/bot.py`

The Telegram bot engine. Runs in a background thread, handles commands and callback queries.

```python
import asyncio
import threading
import logging
from typing import Optional

from telegram import Update, BotCommand
from telegram.ext import (
    Application, CommandHandler, CallbackQueryHandler, ContextTypes,
)

from colab_tracker.notifications.handlers import CommandHandlers

logger = logging.getLogger("colab_tracker")


class TelegramBot:
    """Bidirectional Telegram bot running in a background thread."""
    
    def __init__(self, token: str, chat_id: str, state, gpu_monitor, notifier, settings):
        self.token = token
        self.chat_id = chat_id
        self.state = state
        self.gpu_monitor = gpu_monitor
        self.notifier = notifier
        self.settings = settings
        self._thread: Optional[threading.Thread] = None
        self._app: Optional[Application] = None
        
        self.handlers = CommandHandlers(
            state=state,
            gpu_monitor=gpu_monitor,
            notifier=notifier,
            chat_id=chat_id,
            settings=settings,
        )
    
    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True, name="colab-tracker-bot")
        self._thread.start()
    
    def _run(self):
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._start_polling())
        except Exception as e:
            logger.warning(f"[ColabTracker] Bot thread error: {e}")
    
    async def _start_polling(self):
        self._app = Application.builder().token(self.token).build()
        
        self._app.add_handler(CommandHandler("start", self.handlers.cmd_start))
        self._app.add_handler(CommandHandler("status", self.handlers.cmd_status))
        self._app.add_handler(CommandHandler("stop", self.handlers.cmd_stop))
        self._app.add_handler(CommandHandler("kill", self.handlers.cmd_kill))
        self._app.add_handler(CommandHandler("help", self.handlers.cmd_help))
        self._app.add_handler(CallbackQueryHandler(self.handlers.handle_callback))
        
        await self._app.bot.set_my_commands([
            BotCommand("status", "Current notebook state and GPU usage"),
            BotCommand("stop", "Interrupt current cell execution"),
            BotCommand("kill", "Disconnect GPU immediately"),
            BotCommand("help", "Show all commands"),
        ])
        
        async with self._app:
            await self._app.start()
            await self._app.updater.start_polling(
                allowed_updates=Update.ALL_TYPES,
                drop_pending_updates=True,
            )
            while not self.state.shutdown_event.is_set():
                await asyncio.sleep(1)
            await self._app.updater.stop()
            await self._app.stop()
    
    def stop(self):
        self.state.shutdown_event.set()
```

---

### `src/colab_tracker/notifications/handlers.py`

All Telegram command and callback query handlers.

```python
import _thread
import logging

from telegram import Update
from telegram.ext import ContextTypes

from colab_tracker.core.gpu import disconnect_gpu
from colab_tracker.notifications.formatters import format_status, format_summary, escape

logger = logging.getLogger("colab_tracker")


class CommandHandlers:
    """Handles all Telegram commands and callback queries."""
    
    def __init__(self, state, gpu_monitor, notifier, chat_id: str, settings):
        self.state = state
        self.gpu_monitor = gpu_monitor
        self.notifier = notifier
        self.authorized_chat_id = str(chat_id)
        self.settings = settings
    
    def _is_authorized(self, update: Update) -> bool:
        return str(update.effective_chat.id) == self.authorized_chat_id
    
    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not self._is_authorized(update):
            return
        await update.message.reply_text(
            "🟢 <b>ColabTracker is running</b>\n\n"
            "I'm monitoring your Colab notebook. "
            "You'll receive notifications when cells complete, error out, "
            "or when the notebook finishes.\n\n"
            "Commands:\n"
            "/status — Current state and GPU usage\n"
            "/stop — Interrupt current cell\n"
            "/kill — Disconnect GPU immediately\n"
            "/help — Show this message",
            parse_mode="HTML",
        )
    
    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not self._is_authorized(update):
            return
        gpu = self.gpu_monitor.get_stats()
        text = format_status(
            cells_completed=self.state.cells_completed,
            cells_failed=self.state.cells_failed,
            elapsed=self.state.elapsed_formatted(),
            is_executing=self.state.is_executing,
            gpu_name=gpu.name if gpu else None,
            gpu_memory=gpu.memory_used_formatted if gpu else None,
            gpu_util=gpu.utilization_pct if gpu else None,
        )
        await update.message.reply_text(text, parse_mode="HTML")
    
    async def cmd_stop(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not self._is_authorized(update):
            return
        if not self.state.is_executing:
            await update.message.reply_text("⚠️ No cell is currently executing.", parse_mode="HTML")
            return
        self.state.stop_requested = True
        try:
            _thread.interrupt_main()
            await update.message.reply_text(
                "⏹ <b>Interrupt sent.</b>\nThe current cell will receive a KeyboardInterrupt.",
                parse_mode="HTML",
            )
        except Exception as e:
            await update.message.reply_text(
                f"⚠️ Could not interrupt: {escape(str(e))}", parse_mode="HTML",
            )
    
    async def cmd_kill(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not self._is_authorized(update):
            return
        await update.message.reply_text(
            "🔌 <b>Disconnecting GPU...</b>\nThe runtime will terminate in a few seconds.",
            parse_mode="HTML",
        )
        disconnect_gpu()
    
    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not self._is_authorized(update):
            return
        await update.message.reply_text(
            "📖 <b>ColabTracker commands</b>\n\n"
            "/status — Current notebook state and GPU usage\n"
            "/stop — Interrupt the currently running cell\n"
            "/kill — Disconnect GPU immediately (saves compute units)\n"
            "/help — Show this help message\n\n"
            "<i>More commands coming soon: /metrics, /chart, /mode, /provider</i>",
            parse_mode="HTML",
        )
    
    async def handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        if not self._is_authorized(update):
            await query.answer("Not authorized")
            return
        
        data = query.data
        if data == "kill":
            await query.answer("Disconnecting GPU...")
            self.notifier.send_message("🔌 <b>GPU disconnecting...</b>")
            disconnect_gpu()
        elif data == "summary":
            await query.answer("Generating summary...")
            summary = self.state.get_summary()
            self.notifier.send_message(format_summary(summary))
        else:
            await query.answer(f"Unknown action: {data}")
```

---

### `src/colab_tracker/core/monitor.py`

The main coordinator class. Ties everything together.

```python
import logging
import time
import traceback
from typing import Optional

from IPython import get_ipython

from colab_tracker.config.settings import ColabTrackerSettings
from colab_tracker.config.secrets import require_secret
from colab_tracker.core.state import SharedState
from colab_tracker.core.gpu import GPUMonitor, disconnect_gpu
from colab_tracker.core.completion import CompletionDetector
from colab_tracker.notifications.notify import TelegramNotifier, build_inline_keyboard
from colab_tracker.notifications.bot import TelegramBot
from colab_tracker.notifications.formatters import (
    format_error_notification, format_completion_notification, format_startup,
)

logger = logging.getLogger("colab_tracker")


class ColabMonitor:
    """Main coordinator for ColabTracker."""
    
    def __init__(self, settings: ColabTrackerSettings):
        self.settings = settings
        
        log_level = logging.DEBUG if settings.debug else logging.WARNING
        logging.basicConfig(level=log_level, format="%(message)s")
        logger.setLevel(log_level)
        
        token = require_secret("TELEGRAM_BOT_TOKEN")
        chat_id = require_secret("TELEGRAM_CHAT_ID")
        
        self.state = SharedState()
        self.notifier = TelegramNotifier(token, chat_id)
        self.gpu_monitor = GPUMonitor(self.state)
        self.completion_detector = CompletionDetector(
            state=self.state,
            on_complete=self._on_notebook_complete,
            idle_timeout=settings.idle_timeout,
        )
        self.bot = TelegramBot(
            token=token, chat_id=chat_id, state=self.state,
            gpu_monitor=self.gpu_monitor, notifier=self.notifier, settings=settings,
        )
        
        self._ip = get_ipython()
        if self._ip is None:
            raise RuntimeError(
                "[ColabTracker] IPython not available. "
                "ColabTracker must run inside a Jupyter/Colab notebook."
            )
    
    def activate(self):
        self._ip.events.register("pre_run_cell", self._on_cell_start)
        self._ip.events.register("post_run_cell", self._on_cell_complete)
        self._ip.set_custom_exc((Exception,), self._on_error)
        
        self.gpu_monitor.start()
        self.bot.start()
        
        gpu = self.gpu_monitor.get_stats()
        startup_msg = format_startup(
            gpu_name=gpu.name if gpu else None,
            gpu_memory=gpu.memory_used_formatted if gpu else None,
        )
        self.notifier.send_message(startup_msg)
        print("[ColabTracker] Monitoring active. Check Telegram for notifications.")
    
    def deactivate(self):
        self.state.shutdown_event.set()
        self.state.is_active = False
        try:
            self._ip.events.unregister("pre_run_cell", self._on_cell_start)
            self._ip.events.unregister("post_run_cell", self._on_cell_complete)
        except ValueError:
            pass
        self.completion_detector.cleanup()
        self.bot.stop()
        self.notifier.close()
        print("[ColabTracker] Monitoring stopped.")
    
    def mark_complete(self):
        self.completion_detector.mark_complete()
    
    def _on_cell_start(self, info):
        try:
            self.state.record_cell_start(info.raw_cell)
        except Exception as e:
            logger.warning(f"[ColabTracker] pre_run_cell error: {e}")
    
    def _on_cell_complete(self, result):
        try:
            self.state.record_cell_complete(success=result.success)
            self.completion_detector.cell_finished()
        except Exception as e:
            logger.warning(f"[ColabTracker] post_run_cell error: {e}")
    
    def _on_error(self, shell, etype, evalue, tb, tb_offset=None):
        try:
            tb_text = "".join(traceback.format_exception(etype, evalue, tb))
            self.state.record_cell_complete(
                success=False, error_type=etype.__name__, error_message=str(evalue),
            )
            cell_index = self.state.cells_completed + self.state.cells_failed
            msg = format_error_notification(
                cell_index=cell_index, error_type=etype.__name__,
                error_message=str(evalue), traceback_text=tb_text,
            )
            keyboard = build_inline_keyboard([
                [
                    {"text": "🔌 Disconnect GPU", "callback_data": "kill"},
                    {"text": "📊 Summary", "callback_data": "summary"},
                ],
            ])
            self.notifier.send_message(msg, reply_markup=keyboard)
            self.completion_detector.cell_finished()
        except Exception as e:
            logger.warning(f"[ColabTracker] Error handler failed: {e}")
        
        # CRITICAL: return None to let IPython display the error normally
        return None
    
    def _on_notebook_complete(self, reason: str):
        try:
            gpu = self.gpu_monitor.get_stats()
            msg = format_completion_notification(
                cells_total=self.state.cells_completed + self.state.cells_failed,
                cells_failed=self.state.cells_failed,
                elapsed=self.state.elapsed_formatted(),
                gpu_name=gpu.name if gpu else None,
                gpu_memory=gpu.memory_used_formatted if gpu else None,
                auto_disconnect=self.settings.auto_disconnect,
            )
            keyboard = build_inline_keyboard([
                [
                    {"text": "🔌 Disconnect GPU", "callback_data": "kill"},
                    {"text": "📊 Summary", "callback_data": "summary"},
                ],
            ])
            self.notifier.send_message(msg, reply_markup=keyboard)
            
            if self.settings.auto_disconnect:
                time.sleep(self.settings.disconnect_delay)
                disconnect_gpu()
        except Exception as e:
            logger.warning(f"[ColabTracker] Completion handler error: {e}")
```

---

### `tests/conftest.py`

```python
import pytest
from unittest.mock import MagicMock, patch
from colab_tracker.core.state import SharedState
from colab_tracker.config.settings import ColabTrackerSettings


@pytest.fixture
def state():
    return SharedState()


@pytest.fixture
def settings():
    return ColabTrackerSettings(auto_disconnect=False)


@pytest.fixture
def mock_ipython():
    ip = MagicMock()
    ip.events = MagicMock()
    ip.events.register = MagicMock()
    ip.events.unregister = MagicMock()
    ip.set_custom_exc = MagicMock()
    with patch("colab_tracker.core.monitor.get_ipython", return_value=ip):
        yield ip


@pytest.fixture
def mock_telegram():
    with patch("colab_tracker.notifications.notify.httpx.Client") as mock_client:
        instance = MagicMock()
        instance.post.return_value = MagicMock(status_code=200)
        mock_client.return_value = instance
        yield instance


@pytest.fixture
def mock_gpu():
    mock_result = MagicMock()
    mock_result.returncode = 0
    mock_result.stdout = "Tesla T4, 2048, 15360, 45"
    with patch("colab_tracker.core.gpu.subprocess.run", return_value=mock_result):
        yield


@pytest.fixture
def mock_colab_runtime():
    mock_runtime = MagicMock()
    with patch.dict("sys.modules", {
        "google": MagicMock(), "google.colab": MagicMock(),
        "google.colab.runtime": mock_runtime,
    }):
        yield mock_runtime


@pytest.fixture
def mock_colab_secrets():
    def fake_get(key):
        secrets = {
            "TELEGRAM_BOT_TOKEN": "test_token_123",
            "TELEGRAM_CHAT_ID": "test_chat_456",
        }
        return secrets.get(key)
    mock_userdata = MagicMock()
    mock_userdata.get = fake_get
    with patch.dict("sys.modules", {
        "google": MagicMock(), "google.colab": MagicMock(),
        "google.colab.userdata": mock_userdata,
    }):
        yield mock_userdata
```

---

### `tests/test_monitor.py`

```python
import pytest
from unittest.mock import MagicMock, patch
from colab_tracker.core.monitor import ColabMonitor
from colab_tracker.config.settings import ColabTrackerSettings


class TestColabMonitor:
    def test_activate_registers_hooks(self, mock_ipython, mock_telegram, mock_colab_secrets):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()
        assert mock_ipython.events.register.call_count == 2
        mock_ipython.set_custom_exc.assert_called_once()
    
    def test_deactivate_unregisters_hooks(self, mock_ipython, mock_telegram, mock_colab_secrets):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()
        monitor.deactivate()
        assert mock_ipython.events.unregister.call_count == 2
    
    def test_on_error_returns_none(self, mock_ipython, mock_telegram, mock_colab_secrets):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()
        result = monitor._on_error(
            shell=MagicMock(), etype=ValueError,
            evalue=ValueError("test error"), tb=None,
        )
        assert result is None
    
    def test_cell_tracking(self, mock_ipython, mock_telegram, mock_colab_secrets):
        settings = ColabTrackerSettings(auto_disconnect=False)
        monitor = ColabMonitor(settings)
        monitor.activate()
        cell_info = MagicMock()
        cell_info.raw_cell = "print('hello')"
        monitor._on_cell_start(cell_info)
        result = MagicMock()
        result.success = True
        monitor._on_cell_complete(result)
        assert monitor.state.cells_completed == 1
        assert monitor.state.cells_failed == 0
```

---

### `tests/test_formatters.py`

```python
from colab_tracker.notifications.formatters import (
    escape, truncate_traceback, split_message, format_error_notification, format_status,
)


class TestEscape:
    def test_escapes_html_chars(self):
        assert escape("<script>alert('xss')</script>") == "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;"
    
    def test_escapes_ampersand(self):
        assert escape("a & b") == "a &amp; b"
    
    def test_handles_empty_string(self):
        assert escape("") == ""


class TestTruncateTraceback:
    def test_short_traceback_unchanged(self):
        tb = "short traceback"
        assert truncate_traceback(tb) == tb
    
    def test_long_traceback_truncated(self):
        tb = "x" * 5000
        result = truncate_traceback(tb, max_length=100)
        assert len(result) < 5000
        assert "truncated" in result


class TestSplitMessage:
    def test_short_message_single_chunk(self):
        assert split_message("short message") == ["short message"]
    
    def test_long_message_split(self):
        msg = "line\n" * 2000
        chunks = split_message(msg)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 4096


class TestFormatError:
    def test_basic_error(self):
        msg = format_error_notification(5, "ValueError", "invalid value", "Traceback...")
        assert "cell 5" in msg
        assert "ValueError" in msg
    
    def test_html_in_error_is_escaped(self):
        msg = format_error_notification(1, "TypeError", "expected <class 'int'>", "<script>bad</script>")
        assert "<script>" not in msg
        assert "&lt;script&gt;" in msg


class TestFormatStatus:
    def test_idle_status(self):
        msg = format_status(10, 1, "5m 30s", False)
        assert "idle" in msg
    
    def test_gpu_info_included(self):
        msg = format_status(1, 0, "1m", False, gpu_name="Tesla T4", gpu_util=45)
        assert "Tesla T4" in msg
        assert "45%" in msg
```

---

### `tests/test_state.py`

```python
from colab_tracker.core.state import SharedState


class TestSharedState:
    def test_initial_state(self):
        state = SharedState()
        assert state.cells_completed == 0
        assert state.cells_failed == 0
        assert state.is_active is True
    
    def test_record_successful_cell(self):
        state = SharedState()
        state.record_cell_start("print('hello')")
        state.record_cell_complete(success=True)
        assert state.cells_completed == 1
        assert state.cells_failed == 0
        assert len(state.cell_history) == 1
    
    def test_record_failed_cell(self):
        state = SharedState()
        state.record_cell_start("bad code")
        state.record_cell_complete(success=False, error_type="SyntaxError", error_message="invalid syntax")
        assert state.cells_completed == 0
        assert state.cells_failed == 1
    
    def test_summary(self):
        state = SharedState()
        state.record_cell_start("ok")
        state.record_cell_complete(success=True)
        state.record_cell_start("bad")
        state.record_cell_complete(success=False, error_type="Err", error_message="msg")
        summary = state.get_summary()
        assert summary["cells_total"] == 2
        assert summary["cells_success"] == 1
        assert len(summary["errors"]) == 1
    
    def test_cell_source_truncated(self):
        state = SharedState()
        state.record_cell_start("x" * 10000)
        state.record_cell_complete(success=True)
        assert len(state.cell_history[0].source) <= 500
```

---

### `examples/quickstart.ipynb`

Create a Colab notebook (JSON format) with these cells:

**Cell 1 (markdown):**
```markdown
# ColabTracker Quickstart

## Setup (one time)
1. Create a Telegram bot: message [@BotFather](https://t.me/BotFather), send `/newbot`
2. Get your chat ID: message [@userinfobot](https://t.me/userinfobot)
3. Add to Colab Secrets (🔑 key icon in left sidebar):
   - `TELEGRAM_BOT_TOKEN` → your bot token
   - `TELEGRAM_CHAT_ID` → your chat ID
```

**Cell 2 (code):** `!pip install colab-tracker -q`

**Cell 3 (code):**
```python
import colab_tracker
colab_tracker.start()
```

**Cell 4 (code):** `print("Hello from ColabTracker!")`

**Cell 5 (markdown):** `## Test: Error notification (check Telegram!)`

**Cell 6 (code):** `print(undefined_variable)`

**Cell 7 (markdown):** `## Test: Completion`

**Cell 8 (code):** `colab_tracker.done()`

---

## Phase 1 acceptance criteria

1. ✅ `pip install colab-tracker` works
2. ✅ `colab_tracker.start()` sends startup notification with GPU info
3. ✅ Cell errors send formatted notification with traceback
4. ✅ Error notifications include inline keyboard buttons
5. ✅ Tapping "Summary" sends session summary
6. ✅ Tapping "Disconnect GPU" disconnects the runtime
7. ✅ `/status` returns cells, errors, elapsed, GPU stats
8. ✅ `/stop` sends KeyboardInterrupt to main thread
9. ✅ `/kill` disconnects GPU immediately
10. ✅ `/help` shows available commands
11. ✅ `colab_tracker.done()` sends completion notification + disconnects GPU
12. ✅ Idle timeout (60s) triggers completion
13. ✅ Long tracebacks truncated and split for 4096 char limit
14. ✅ HTML characters in tracebacks properly escaped
15. ✅ `colab_tracker.stop()` unregisters hooks and stops threads
16. ✅ ColabTracker errors never crash user's notebook cells
17. ✅ Secrets read from Colab Secrets panel
18. ✅ Unauthorized Telegram users cannot control the notebook
19. ✅ `pytest tests/ -v` passes all tests
20. ✅ `ruff check src/` has no errors

## What comes next (Phase 2)

Phase 2 adds: training metrics tracker (auto-detect Keras/PyTorch/HF), anomaly detection (loss spikes, NaN, stalls), loss/accuracy charts, `/metrics` and `/chart` commands, remote training stop.

The `colab_tracker.start()` API already accepts Phase 2 params (`metrics_interval`, `anomaly_detection`) — they're ignored until Phase 2.
