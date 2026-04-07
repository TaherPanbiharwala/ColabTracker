import _thread
import contextlib
import logging
from typing import Any

from telegram import Update
from telegram.ext import ContextTypes

from colab_tracker.core.gpu import disconnect_gpu
from colab_tracker.notifications.formatters import escape, format_status, format_summary

logger = logging.getLogger("colab_tracker")


class CommandHandlers:
    """Handles all Telegram commands and callback queries."""

    def __init__(
        self,
        state: Any,
        gpu_monitor: Any,
        notifier: Any,
        chat_id: str,
        settings: Any,
    ) -> None:
        self.state = state
        self.gpu_monitor = gpu_monitor
        self.notifier = notifier
        self.authorized_chat_id = str(chat_id)
        self.settings = settings

    def _is_authorized(self, update: Update) -> bool:
        return str(update.effective_chat.id) == self.authorized_chat_id

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        await update.message.reply_text(
            "Hi! I'm <b>ColabTracker</b> 🤖\n"
            "I watch your Colab notebook and ping you here.\n\n"
            "<b>Here's what I can do:</b>\n"
            "/status \u2014 Current state, GPU usage, elapsed time\n"
            "/stop \u2014 Interrupt the running cell (KeyboardInterrupt)\n"
            "/kill \u2014 Disconnect GPU immediately\n"
            "/newchat \u2014 Reset session counters for a fresh start\n"
            "/help \u2014 Show this message\n\n"
            "<b>Tips:</b>\n"
            "\u2022 Add secrets to Colab (🔑 sidebar): <code>TELEGRAM_BOT_TOKEN</code>, "
            "<code>TELEGRAM_CHAT_ID</code>\n"
            "\u2022 Tap inline buttons on error/completion notifications\n"
            "\u2022 Call <code>colab_tracker.done()</code> to signal manual completion",
            parse_mode="HTML",
        )

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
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

    async def cmd_stop(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        if not self.state.is_executing:
            await update.message.reply_text(
                "⚠️ No cell is currently executing.", parse_mode="HTML"
            )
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
                f"⚠️ Could not interrupt: {escape(str(e))}", parse_mode="HTML"
            )

    async def cmd_kill(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        await update.message.reply_text(
            "🔌 <b>Disconnecting GPU...</b>\nThe runtime will terminate in a few seconds.",
            parse_mode="HTML",
        )
        disconnect_gpu()

    async def cmd_newchat(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        self.state.reset()
        await update.message.reply_text(
            "🔄 <b>Session reset.</b>\nCounters cleared. Fresh start!",
            parse_mode="HTML",
        )

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        await update.message.reply_text(
            "📖 <b>ColabTracker commands</b>\n\n"
            "/status \u2014 Current notebook state and GPU usage\n"
            "/stop \u2014 Interrupt the currently running cell\n"
            "/kill \u2014 Disconnect GPU immediately (saves compute units)\n"
            "/newchat \u2014 Reset session counters for a fresh start\n"
            "/help \u2014 Show this help message\n\n"
            "<i>More commands coming soon: /metrics, /chart, /mode</i>",
            parse_mode="HTML",
        )

    async def handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not self._is_authorized(update):
            await query.answer("Not authorized")
            return

        data = query.data

        if data == "kill":
            # Cancel any pending keepalive timer before disconnecting
            if self.state.keepalive_timer is not None:
                self.state.keepalive_timer.cancel()
                self.state.keepalive_timer = None
            await query.answer("Disconnecting GPU...")
            self.notifier.send_message("🔌 <b>GPU disconnecting...</b>")
            disconnect_gpu()

        elif data == "keepalive":
            if self.state.keepalive_timer is not None:
                self.state.keepalive_timer.cancel()
                self.state.keepalive_timer = None
            await query.answer("Staying connected!")
            self.notifier.send_message(
                "⏸ <b>Keeping GPU alive.</b>\n"
                "The runtime will remain connected. "
                "Use /kill when you're done to save compute units."
            )
            with contextlib.suppress(Exception):
                await query.edit_message_reply_markup(reply_markup=None)

        elif data == "summary":
            await query.answer("Generating summary...")
            summary = self.state.get_summary()
            self.notifier.send_message(format_summary(summary))

        else:
            await query.answer(f"Unknown action: {data}")
