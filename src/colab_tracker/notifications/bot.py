import asyncio
import contextlib
import logging
import threading
from typing import Any, Optional

from telegram import BotCommand, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler

from colab_tracker.notifications.handlers import CommandHandlers

logger = logging.getLogger("colab_tracker")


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
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="colab-tracker-bot"
        )
        self._thread.start()

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._start_polling())
        except Exception as e:
            logger.warning(f"[ColabTracker] Bot thread error: {e}")
        finally:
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
            self._app.add_handler(CallbackQueryHandler(self.handlers.handle_callback))

            await self._app.bot.set_my_commands([
                BotCommand("status", "Current notebook state and GPU usage"),
                BotCommand("stop", "Interrupt current cell execution"),
                BotCommand("kill", "Disconnect GPU immediately"),
                BotCommand("newchat", "Reset session counters"),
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
        except Exception as e:
            logger.warning(f"[ColabTracker] Bot polling error: {e}")

    def stop(self) -> None:
        self.state.shutdown_event.set()
