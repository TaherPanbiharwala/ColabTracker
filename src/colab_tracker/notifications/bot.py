import asyncio
import contextlib
import logging
import threading
from typing import Any, Optional

from telegram import BotCommand, Update
from telegram.error import Conflict
from telegram.ext import Application, CallbackQueryHandler, CommandHandler

from colab_tracker.notifications.handlers import CommandHandlers

logger = logging.getLogger("colab_tracker")

# Silence python-telegram-bot's internal Updater logger. Its retry loop prints
# a full traceback per retry on Conflict (a stale polling session from a prior
# Colab runtime), which floods the notebook output with scary multi-line errors
# even though the conflict self-resolves in ~60s. Our own _handle_bot_error
# below logs a single one-line DEBUG message instead.
logging.getLogger("telegram.ext.Updater").setLevel(logging.CRITICAL)


async def _handle_bot_error(_update: Any, context: Any) -> None:
    """
    Application-level error handler. Swallows expected Telegram errors
    (Conflict from stale polling sessions) and logs unexpected ones at WARNING.

    Module-level (not a closure inside _start_polling) so the integration test
    suite can call it directly without spinning up a real Application.
    """
    err = getattr(context, "error", None)
    if isinstance(err, Conflict):
        logger.debug(
            "[ColabTracker] Telegram polling conflict — another bot instance "
            "is still polling this token. Self-resolves in ~60s."
        )
        return
    logger.warning(f"[ColabTracker] Bot error: {err}")


class TelegramBot:
    """Bidirectional Telegram bot running in a background daemon thread."""

    def __init__(
        self,
        token: str,
        chat_id: str,
        state: Any,
        gpu_monitor: Any,
        notifier: Any,
        settings: Any,
    ) -> None:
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

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="colab-tracker-bot")
        self._thread.start()

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._start_polling())
        except Exception as e:
            logger.warning(f"[ColabTracker] Bot thread error: {e}")
        finally:
            # Cancel any pending tasks so loop.close() doesn't warn about
            # "Task was destroyed but it is pending!" — python-telegram-bot
            # can leave background tasks alive after a failure in
            # _start_polling.
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            with contextlib.suppress(Exception):
                loop.close()

    async def _start_polling(self) -> None:
        try:
            self._app = Application.builder().token(self.token).build()

            self._app.add_handler(CommandHandler("start", self.handlers.cmd_start))
            self._app.add_handler(CommandHandler("status", self.handlers.cmd_status))
            self._app.add_handler(CommandHandler("stop", self.handlers.cmd_stop))
            self._app.add_handler(CommandHandler("kill", self.handlers.cmd_kill))
            self._app.add_handler(CommandHandler("newchat", self.handlers.cmd_newchat))
            self._app.add_handler(CommandHandler("help", self.handlers.cmd_help))
            # Phase 2: training intelligence commands
            self._app.add_handler(CommandHandler("metrics", self.handlers.cmd_metrics))
            self._app.add_handler(CommandHandler("chart", self.handlers.cmd_chart))
            self._app.add_handler(CommandHandler("save", self.handlers.cmd_save))
            # Phase 3: AI patching commands
            self._app.add_handler(CommandHandler("mode", self.handlers.cmd_mode))
            self._app.add_handler(CommandHandler("provider", self.handlers.cmd_provider))
            self._app.add_handler(CommandHandler("cost", self.handlers.cmd_cost))
            self._app.add_handler(CallbackQueryHandler(self.handlers.handle_callback))
            self._app.add_error_handler(_handle_bot_error)

            await self._app.bot.set_my_commands(
                [
                    BotCommand("status", "Current notebook state and GPU usage"),
                    BotCommand("stop", "Interrupt current cell execution"),
                    BotCommand("kill", "Disconnect GPU immediately"),
                    BotCommand("metrics", "Latest training metrics"),
                    BotCommand("chart", "Loss/accuracy chart (photo)"),
                    BotCommand("save", "Save result files to Google Drive"),
                    BotCommand("mode", "View or change AI patching mode"),
                    BotCommand("provider", "View or switch AI provider"),
                    BotCommand("cost", "Show AI spending today"),
                    BotCommand("newchat", "Reset session counters"),
                    BotCommand("help", "Show all commands"),
                ]
            )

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
        except Exception as e:
            logger.warning(f"[ColabTracker] Bot polling error: {e}")

    def stop(self) -> None:
        self.state.shutdown_event.set()
