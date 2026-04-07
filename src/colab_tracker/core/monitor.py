import contextlib
import logging
import threading
import traceback
from typing import Any, Optional

from IPython import get_ipython  # type: ignore[import]

from colab_tracker.config.secrets import require_secret
from colab_tracker.config.settings import ColabTrackerSettings
from colab_tracker.core.completion import CompletionDetector
from colab_tracker.core.gpu import GPUMonitor, disconnect_gpu
from colab_tracker.core.state import SharedState
from colab_tracker.notifications.bot import TelegramBot
from colab_tracker.notifications.formatters import (
    format_completion_notification,
    format_error_notification,
    format_startup,
)
from colab_tracker.notifications.notify import TelegramNotifier, build_inline_keyboard

logger = logging.getLogger("colab_tracker")


class ColabMonitor:
    """Main coordinator for ColabTracker."""

    def __init__(self, settings: ColabTrackerSettings) -> None:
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
            token=token,
            chat_id=chat_id,
            state=self.state,
            gpu_monitor=self.gpu_monitor,
            notifier=self.notifier,
            settings=settings,
        )

        self._ip = get_ipython()
        if self._ip is None:
            raise RuntimeError(
                "[ColabTracker] IPython not available. "
                "ColabTracker must run inside a Jupyter/Colab notebook."
            )

    def activate(self) -> None:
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

    def deactivate(self) -> None:
        self.state.shutdown_event.set()
        self.state.is_active = False
        try:
            self._ip.events.unregister("pre_run_cell", self._on_cell_start)
            self._ip.events.unregister("post_run_cell", self._on_cell_complete)
        except ValueError:
            pass
        if self.state.keepalive_timer is not None:
            self.state.keepalive_timer.cancel()
            self.state.keepalive_timer = None
        self.completion_detector.cleanup()
        self.bot.stop()
        self.notifier.close()
        print("[ColabTracker] Monitoring stopped.")

    def mark_complete(self) -> None:
        self.completion_detector.mark_complete()

    def _on_cell_start(self, info: Any) -> None:
        try:
            # CRITICAL: reset stop flag each cell so /stop doesn't kill future cells
            self.state.stop_requested = False
            self.state.record_cell_start(info.raw_cell)
        except Exception as e:
            logger.warning(f"[ColabTracker] pre_run_cell error: {e}")

    def _on_cell_complete(self, result: Any) -> None:
        try:
            self.state.record_cell_complete(success=result.success)
            self.completion_detector.cell_finished()
        except Exception as e:
            logger.warning(f"[ColabTracker] post_run_cell error: {e}")

    def _on_error(
        self,
        shell: Any,
        etype: Any,
        evalue: Any,
        tb: Any,
        tb_offset: Any = None,
    ) -> None:
        try:
            tb_text = "".join(traceback.format_exception(etype, evalue, tb))
            self.state.record_cell_complete(
                success=False,
                error_type=etype.__name__ if etype else "Unknown",
                error_message=str(evalue)[:500] if evalue else "",
            )
            cell_index = self.state.cells_completed + self.state.cells_failed
            msg = format_error_notification(
                cell_index=cell_index,
                error_type=etype.__name__ if etype else "Unknown",
                error_message=str(evalue),
                traceback_text=tb_text,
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

        # MUST call showtraceback explicitly — returning None alone suppresses display
        with contextlib.suppress(Exception):
            shell.showtraceback((etype, evalue, tb), tb_offset=tb_offset)
        return None

    def _on_notebook_complete(self, reason: str) -> None:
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
                    {"text": "🔌 Disconnect now", "callback_data": "kill"},
                    {"text": "⏸ Keep alive", "callback_data": "keepalive"},
                    {"text": "📊 Summary", "callback_data": "summary"},
                ],
            ])
            self.notifier.send_message(msg, reply_markup=keyboard)

            if self.settings.auto_disconnect:
                timeout = self.settings.keepalive_timeout

                def _auto_disconnect() -> None:
                    try:
                        self.state.keepalive_timer = None
                        self.notifier.send_message(
                            "🔌 <b>Auto-disconnecting GPU</b> (no response in 5 minutes)."
                        )
                        disconnect_gpu()
                    except Exception as e:
                        logger.warning(f"[ColabTracker] Auto-disconnect error: {e}")

                timer: Optional[threading.Timer] = threading.Timer(timeout, _auto_disconnect)
                timer.daemon = True
                self.state.keepalive_timer = timer
                timer.start()

        except Exception as e:
            logger.warning(f"[ColabTracker] Completion handler error: {e}")
