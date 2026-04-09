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
        # Injected by ColabMonitor.__init__ after bot construction (no circular import)
        self._monitor: Any = None

    def _is_authorized(self, update: Update) -> bool:
        return str(update.effective_chat.id) == self.authorized_chat_id

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        await update.message.reply_text(
            "Hi! I'm <b>ColabTracker</b> 🤖\n"
            "I watch your Colab notebook and ping you here.\n\n"
            "<b>Commands:</b>\n"
            "/status — Current state, GPU usage, elapsed time\n"
            "/stop — Interrupt the running cell (KeyboardInterrupt)\n"
            "/kill — Disconnect GPU immediately\n"
            "/metrics — Latest training metrics\n"
            "/chart — Loss/accuracy chart (photo)\n"
            "/save — Save result files to Google Drive\n"
            "/mode — View or change AI patching mode\n"
            "/provider — View or switch AI provider\n"
            "/cost — Show AI spending today\n"
            "/newchat — Reset session counters\n"
            "/help — Show this message\n\n"
            "<b>Tips:</b>\n"
            "• Add secrets to Colab (🔑 sidebar): <code>TELEGRAM_BOT_TOKEN</code>, "
            "<code>TELEGRAM_CHAT_ID</code>\n"
            "• Tap inline buttons on error/completion notifications\n"
            "• Call <code>colab_tracker.done()</code> to signal manual completion",
            parse_mode="HTML",
        )

    async def cmd_status(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        gpu = self.gpu_monitor.get_stats()
        completed, failed = self.state.snapshot_counts()
        text = format_status(
            cells_completed=completed,
            cells_failed=failed,
            elapsed=self.state.elapsed_formatted(),
            is_executing=self.state.get_is_executing(),
            gpu_name=gpu.name if gpu else None,
            gpu_memory=gpu.memory_used_formatted if gpu else None,
            gpu_util=gpu.utilization_pct if gpu else None,
        )
        await update.message.reply_text(text, parse_mode="HTML")

    async def cmd_stop(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update):
            return
        if not self.state.get_is_executing():
            await update.message.reply_text("⚠️ No cell is currently executing.", parse_mode="HTML")
            return
        self.state.set_stop_requested(True)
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
            "/status — Current notebook state and GPU usage\n"
            "/stop — Interrupt the currently running cell\n"
            "/kill — Disconnect GPU immediately (saves compute units)\n"
            "/metrics — Latest training metrics (text)\n"
            "/chart — Loss/accuracy chart (sent as photo)\n"
            "/save — Zip result files and save to Google Drive\n"
            "/mode — View or change AI patching mode\n"
            "/provider — View or switch AI provider\n"
            "/cost — Show AI spending today\n"
            "/newchat — Reset session counters for a fresh start\n"
            "/help — Show this help message",
            parse_mode="HTML",
        )

    # ── Phase 3: AI patching commands ────────────────────────────────────────

    async def cmd_mode(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """View or change patching mode."""
        if not self._is_authorized(update):
            return
        args = context.args
        if args:
            result = self._monitor.mode_controller.set_mode(args[0])
            await update.message.reply_text(result, parse_mode="HTML")
        else:
            display = self._monitor.mode_controller.get_mode_display()
            await update.message.reply_text(display, parse_mode="HTML")

    async def cmd_provider(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """View or switch AI provider."""
        if not self._is_authorized(update):
            return
        args = context.args
        if args:
            provider_name = args[0].lower()
            try:
                from colab_tracker.ai.provider import create_provider

                new_provider = create_provider(provider_name)
                if new_provider.is_available():
                    self._monitor.ai_provider = new_provider
                    self._monitor.state.current_provider = provider_name
                    await update.message.reply_text(
                        f"Switched to <b>{new_provider.name}</b>",
                        parse_mode="HTML",
                    )
                else:
                    await update.message.reply_text(
                        f"Provider '{escape(provider_name)}' not configured. "
                        f"Add the API key to Colab Secrets.",
                        parse_mode="HTML",
                    )
            except ValueError as e:
                await update.message.reply_text(str(e), parse_mode="HTML")
        else:
            from colab_tracker.ai.provider import list_providers

            await update.message.reply_text(list_providers(), parse_mode="HTML")

    async def cmd_cost(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show AI spending summary."""
        if not self._is_authorized(update):
            return
        summary = self._monitor.mode_controller.get_cost_summary()
        await update.message.reply_text(summary, parse_mode="HTML")

    # ── Phase 2: Training commands ────────────────────────────────────────────

    async def cmd_metrics(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Send latest training metrics as text."""
        if not self._is_authorized(update):
            return
        if self._monitor is None or not self._monitor.training_tracker.metrics_history:
            await update.message.reply_text(
                "No training metrics available yet.\n"
                "Metrics are collected automatically when Keras/HF/Lightning training is detected, "
                "or via <code>colab_tracker.log()</code>.",
                parse_mode="HTML",
            )
            return
        latest = self._monitor.training_tracker.get_latest()
        if latest is None:
            await update.message.reply_text("No metrics recorded yet.", parse_mode="HTML")
            return
        from colab_tracker.notifications.formatters import format_training_update

        msg = format_training_update(
            metrics=latest,
            elapsed=self._monitor.training_tracker._training_elapsed(),
            eta=self._monitor.training_tracker._estimate_eta(latest),
        )
        await update.message.reply_text(msg, parse_mode="HTML")

    async def cmd_chart(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Generate and send training chart as a Telegram photo."""
        if not self._is_authorized(update):
            return
        if self._monitor is None:
            await update.message.reply_text("Tracker not active.", parse_mode="HTML")
            return
        history = self._monitor.training_tracker.get_history()
        if len(history) < 2:
            await update.message.reply_text(
                "Not enough data for a chart yet (need 2+ epochs).", parse_mode="HTML"
            )
            return
        try:
            from colab_tracker.notifications.charts import generate_training_chart

            chart_bytes = generate_training_chart(history)
            if chart_bytes:
                self.notifier.send_photo(chart_bytes, caption="📈 Training progress")
            else:
                await update.message.reply_text(
                    "Could not generate chart. Make sure matplotlib is installed.",
                    parse_mode="HTML",
                )
        except Exception as e:
            # Never let a chart failure propagate into telegram.ext and kill
            # the bot polling thread (CLAUDE.md never-crash rule).
            logger.warning(f"[ColabTracker] /chart failed: {e}")
            with contextlib.suppress(Exception):
                await update.message.reply_text(
                    f"❌ Chart error: {escape(str(e))}", parse_mode="HTML"
                )

    async def cmd_save(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Zip result files and save to Google Drive."""
        if not self._is_authorized(update):
            return
        await update.message.reply_text("💾 Finding and zipping result files...", parse_mode="HTML")
        try:
            from colab_tracker.core.downloader import save_results_to_drive

            save_results_to_drive(self.notifier, drive_folder=self.settings.drive_folder)
        except Exception as e:
            logger.warning(f"[ColabTracker] /save failed: {e}")
            with contextlib.suppress(Exception):
                self.notifier.send_message(f"❌ Save error: {escape(str(e))}")

    # ── Callback query handler ────────────────────────────────────────────────

    async def handle_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not self._is_authorized(update):
            await query.answer("Not authorized")
            return

        data = query.data

        if data == "kill":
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

        elif data == "chart":
            await query.answer("Generating chart...")
            try:
                if self._monitor is not None:
                    history = self._monitor.training_tracker.get_history()
                    from colab_tracker.notifications.charts import generate_training_chart

                    chart_bytes = generate_training_chart(history)
                    if chart_bytes:
                        self.notifier.send_photo(chart_bytes, caption="📈 Training progress")
                    else:
                        self.notifier.send_message("Not enough data for a chart yet.")
                else:
                    self.notifier.send_message("Tracker not active.")
            except Exception as e:
                logger.warning(f"[ColabTracker] chart callback failed: {e}")
                with contextlib.suppress(Exception):
                    self.notifier.send_message(f"❌ Chart error: {escape(str(e))}")

        elif data == "stop_training":
            await query.answer("Stopping training...")
            if self._monitor is not None:
                result = self._monitor.interruptor.request_stop()
                self.notifier.send_message(f"⏹ {result}")
            else:
                self.state.set_stop_requested(True)
                try:
                    _thread.interrupt_main()
                    self.notifier.send_message("⏹ Stop signal sent.")
                except Exception as e:
                    self.notifier.send_message(f"⚠️ Could not interrupt: {escape(str(e))}")

        elif data == "mute_training":
            await query.answer("Updates muted")
            if self._monitor is not None:
                self._monitor.training_tracker.mute()
            self.notifier.send_message(
                "🔕 Training updates muted. Send /metrics for a manual check."
            )

        elif data == "continue_training":
            await query.answer("Continuing...")
            self.notifier.send_message("▶ Training continues.")

        elif data == "save_drive":
            await query.answer("Saving to Drive...")
            try:
                from colab_tracker.core.downloader import save_results_to_drive

                save_results_to_drive(self.notifier, drive_folder=self.settings.drive_folder)
            except Exception as e:
                logger.warning(f"[ColabTracker] save_drive callback failed: {e}")
                with contextlib.suppress(Exception):
                    self.notifier.send_message(f"❌ Save error: {escape(str(e))}")

        elif data == "ask_ai_anomaly":
            await query.answer("Analyzing...")
            if self._monitor is not None and self._monitor.ai_provider is not None:
                self.notifier.send_message(
                    "AI anomaly analysis requires an error context. "
                    "Use /metrics and /chart to investigate."
                )
            else:
                self.notifier.send_message(
                    "AI not configured. Add a free API key to Colab Secrets."
                )

        elif data.startswith("apply:"):
            patch_id = data.split(":", 1)[1]
            await query.answer("Applying fix...")
            if self._monitor is not None:
                success = self._monitor.patch_manager.apply_patch(patch_id)
                if success:
                    self.notifier.send_message("Patch applied successfully! Cell rerun.")
                else:
                    self.notifier.send_message("Patch failed. Original code preserved.")

        elif data.startswith("reject:"):
            patch_id = data.split(":", 1)[1]
            await query.answer("Patch rejected")
            if self._monitor is not None:
                self._monitor.patch_manager.reject_patch(patch_id)
            self.notifier.send_message("Patch rejected. No changes made.")

        elif data.startswith("diff:"):
            patch_id = data.split(":", 1)[1]
            await query.answer("Generating diff...")
            if self._monitor is not None:
                diff = self._monitor.patch_manager.get_diff(patch_id)
                if diff:
                    from colab_tracker.notifications.formatters import format_diff

                    self.notifier.send_message(format_diff(diff))
                else:
                    self.notifier.send_message("Could not generate diff.")

        elif data == "gpu_screenshot":
            await query.answer("Generating GPU card...")
            try:
                from colab_tracker.notifications.charts import generate_gpu_card

                gpu = self.gpu_monitor.get_stats()
                card = generate_gpu_card(gpu)
                if card:
                    self.notifier.send_photo(card, caption="🖥 GPU status")
                else:
                    self.notifier.send_message("Could not generate GPU card.")
            except Exception as e:
                logger.warning(f"[ColabTracker] gpu_screenshot callback failed: {e}")
                with contextlib.suppress(Exception):
                    self.notifier.send_message(f"❌ GPU card error: {escape(str(e))}")

        else:
            await query.answer(f"Unknown action: {data}")
