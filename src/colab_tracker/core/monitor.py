import contextlib
import logging
import threading
import traceback
from typing import Any, Optional

from IPython import get_ipython  # type: ignore[import]

from colab_tracker.config.secrets import require_secret
from colab_tracker.config.settings import ColabTrackerSettings
from colab_tracker.control.actions import PatchManager
from colab_tracker.control.interrupt import TrainingInterruptor
from colab_tracker.control.modes import ModeController
from colab_tracker.core.anomaly import AnomalyConfig, AnomalyDetector
from colab_tracker.core.classifier import ErrorClassifier
from colab_tracker.core.completion import CompletionDetector
from colab_tracker.core.gpu import GPUMonitor, disconnect_gpu
from colab_tracker.core.state import SharedState
from colab_tracker.core.tracker import TrainingTracker
from colab_tracker.notifications.bot import TelegramBot
from colab_tracker.notifications.formatters import (
    format_completion_notification,
    format_error_notification,
    format_error_with_classification,
    format_patch_proposal,
    format_startup,
    format_training_complete,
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

        # Phase 2: training intelligence components
        self.training_tracker = TrainingTracker(
            state=self.state,
            notifier=self.notifier,
            settings=settings,
        )
        self.interruptor = TrainingInterruptor(self.state)

        if settings.anomaly_detection:
            self.training_tracker.anomaly_detector = AnomalyDetector(AnomalyConfig())

        # Wire training-end callback
        self.training_tracker._on_training_end = self._on_training_end

        # Phase 3: AI components
        self.mode_controller = ModeController(initial_mode=settings.mode)
        self.classifier = ErrorClassifier()
        self.patch_manager = PatchManager(
            state=self.state,
            notifier=self.notifier,
            mode_controller=self.mode_controller,
            max_retries=settings.max_retries,
        )

        self.ai_provider = None
        if settings.provider and settings.provider.lower() != "none":
            try:
                from colab_tracker.ai.provider import create_provider

                self.ai_provider = create_provider(settings.provider)
                if self.ai_provider.is_available():
                    self.state.ai_enabled = True
                    self.state.current_provider = settings.provider
                else:
                    logger.warning(
                        f"[ColabTracker] Provider '{settings.provider}' not configured. "
                        f"AI patching disabled. Add the API key to Colab Secrets."
                    )
                    self.ai_provider = None
            except Exception as e:
                logger.warning(f"[ColabTracker] AI provider init failed: {e}")
                self.ai_provider = None

        self.bot = TelegramBot(
            token=token,
            chat_id=chat_id,
            state=self.state,
            gpu_monitor=self.gpu_monitor,
            notifier=self.notifier,
            settings=settings,
        )
        # Give handlers a reference back to this monitor (no circular import —
        # handlers.py never imports monitor.py)
        self.bot.handlers._monitor = self

        self._ip = get_ipython()
        if self._ip is None:
            raise RuntimeError(
                "[ColabTracker] IPython not available. "
                "ColabTracker must run inside a Jupyter/Colab notebook."
            )

        self._hooked_framework: Optional[str] = None

    def activate(self) -> None:
        self._ip.events.register("pre_run_cell", self._on_cell_start)
        self._ip.events.register("post_run_cell", self._on_cell_complete)
        self._ip.set_custom_exc((Exception,), self._on_error)

        self.gpu_monitor.start()
        self.bot.start()

        # Phase 2: auto-detect and hook into the ML framework.
        # Try eagerly first (covers users who imported their framework before
        # calling start()), then install a lazy import hook so frameworks
        # imported AFTER start() also get patched — this is the common Colab
        # flow where the user does `colab_tracker.start()` in cell 2 and
        # `import tensorflow as tf; model.fit(...)` in cell 3.
        try:
            from colab_tracker.frameworks import install_hooks

            self._hooked_framework = install_hooks(self.training_tracker)
            if self._hooked_framework:
                print(
                    f"[ColabTracker] Auto-detected {self._hooked_framework} "
                    "— training metrics will be tracked automatically."
                )
        except Exception as e:
            logger.warning(f"[ColabTracker] Framework hook install failed: {e}")

        gpu = self.gpu_monitor.get_stats()
        startup_msg = format_startup(
            gpu_name=gpu.name if gpu else None,
            gpu_memory=gpu.memory_used_formatted if gpu else None,
        )
        self.notifier.send_message(startup_msg)
        print("[ColabTracker] Monitoring active. Check Telegram for notifications.")

    def deactivate(self) -> None:
        self.state.shutdown_event.set()

        # Phase 2: clean up framework hooks before stopping the bot
        try:
            from colab_tracker.frameworks import remove_hooks

            remove_hooks()
        except Exception as e:
            logger.warning(f"[ColabTracker] Framework hook removal failed: {e}")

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
            # CRITICAL: reset stop flag each cell so /stop doesn't kill future
            # cells. Uses the locked accessor to avoid racing the Telegram
            # handler thread that sets the flag (see Batch 1 bugfix).
            self.state.clear_stop_requested()
            self.state.record_cell_start(info.raw_cell)

            # Lazy framework hook: re-run detection at every cell boundary so
            # a framework imported in a PRIOR cell gets hooked before the
            # user's next fit() call. We deliberately do NOT patch
            # builtins.__import__ — that fires during library-internal init
            # and races with half-initialized classes (observed with Keras 3:
            # capturing `keras.Model.fit` mid-tf-init produced AttributeError:
            # module 'keras.src.backend' has no attribute 'numpy' on the
            # user's fit call). pre_run_cell is the right seam: prior imports
            # have fully settled by now. install_hooks() is idempotent, so
            # calling it per cell is effectively free.
            #
            # Known limitation: same-cell `import tf; model.fit(...)` won't
            # auto-detect — pre_run_cell fires BEFORE the imports. Workaround:
            # split imports into a prior cell, or use colab_tracker.log().
            if self._hooked_framework is None:
                try:
                    from colab_tracker.frameworks import install_hooks

                    self._hooked_framework = install_hooks(self.training_tracker)
                    if self._hooked_framework:
                        logger.debug(
                            f"[ColabTracker] Lazy-hooked {self._hooked_framework} at cell start"
                        )
                except Exception as e:
                    logger.debug(f"[ColabTracker] Lazy hook install failed: {e}")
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
            error_type = etype.__name__ if etype else "Unknown"
            error_message = str(evalue)[:500] if evalue else ""
            tb_text = "".join(traceback.format_exception(etype, evalue, tb))

            self.state.record_cell_complete(
                success=False,
                error_type=error_type,
                error_message=error_message,
            )
            completed, failed = self.state.snapshot_counts()
            cell_index = completed + failed

            # Phase 3: classify the error
            classification = self.classifier.classify(
                error_type=error_type,
                error_message=error_message,
                traceback_text=tb_text,
            )

            # Decide what to do based on mode
            if not self.mode_controller.should_use_ai() or self.ai_provider is None:
                self._send_error_notification(
                    cell_index, error_type, str(evalue), tb_text, classification
                )
            elif self.mode_controller.should_auto_apply(classification.auto_fixable):
                self._auto_fix_error(cell_index, error_type, str(evalue), tb_text, classification)
            else:
                self._suggest_fix(cell_index, error_type, str(evalue), tb_text, classification)

            self.completion_detector.cell_finished()
        except Exception as e:
            logger.warning(f"[ColabTracker] Error handler failed: {e}")

        # MUST call showtraceback explicitly — returning None suppresses display
        with contextlib.suppress(Exception):
            shell.showtraceback((etype, evalue, tb), tb_offset=tb_offset)
        return None

    def _send_error_notification(
        self,
        cell_index: int,
        error_type: str,
        error_message: str,
        tb_text: str,
        classification: Any,
    ) -> None:
        """Send error to Telegram without AI involvement."""
        if self.mode_controller.should_use_ai():
            # AI mode but no provider — show classification
            msg = format_error_with_classification(
                cell_index, error_type, error_message, tb_text, classification
            )
        else:
            msg = format_error_notification(
                cell_index=cell_index,
                error_type=error_type,
                error_message=error_message,
                traceback_text=tb_text,
            )
        keyboard = build_inline_keyboard(
            [
                [
                    {"text": "🔌 Disconnect GPU", "callback_data": "kill"},
                    {"text": "📊 Summary", "callback_data": "summary"},
                ],
            ]
        )
        self.notifier.send_message(msg, reply_markup=keyboard)

    def _suggest_fix(
        self,
        cell_index: int,
        error_type: str,
        error_message: str,
        tb_text: str,
        classification: Any,
    ) -> None:
        """Get AI fix and send to user for approval."""
        from colab_tracker.ai.prompts import build_context_from_state

        error_msg = format_error_with_classification(
            cell_index, error_type, error_message, tb_text, classification
        )
        self.notifier.send_message(error_msg)
        self.notifier.send_message("Asking AI for a fix...")

        context = build_context_from_state(self.state)
        context.update(
            {
                "error_type": error_type,
                "error_message": error_message,
                "cell_index": cell_index,
            }
        )

        diagnosis = self.ai_provider.diagnose(
            cell_source=self.state.current_cell_source,
            traceback_text=tb_text,
            context=context,
        )

        if diagnosis is None:
            self.notifier.send_message("AI could not generate a fix for this error.")
            return

        self.mode_controller.record_cost(diagnosis.cost_usd)

        patch = self.patch_manager.create_patch(
            cell_index=cell_index,
            original_code=self.state.current_cell_source,
            diagnosis=diagnosis,
        )

        fix_msg = format_patch_proposal(patch, diagnosis)
        keyboard = build_inline_keyboard(
            [
                [
                    {"text": "Apply & rerun", "callback_data": f"apply:{patch.patch_id}"},
                    {"text": "Reject", "callback_data": f"reject:{patch.patch_id}"},
                ],
                [
                    {"text": "View diff", "callback_data": f"diff:{patch.patch_id}"},
                ],
            ]
        )
        self.notifier.send_message(fix_msg, reply_markup=keyboard)

    def _auto_fix_error(
        self,
        cell_index: int,
        error_type: str,
        error_message: str,
        tb_text: str,
        classification: Any,
    ) -> None:
        """Automatically fix a safe error without asking the user."""
        from colab_tracker.ai.prompts import build_context_from_state

        if not self.patch_manager.can_retry(cell_index):
            self.notifier.send_message(
                f"Cell {cell_index} has exceeded retry limit "
                f"({self.patch_manager.max_retries}). Skipping auto-fix."
            )
            self._send_error_notification(
                cell_index, error_type, error_message, tb_text, classification
            )
            return

        error_msg = format_error_with_classification(
            cell_index, error_type, error_message, tb_text, classification
        )
        self.notifier.send_message(error_msg)
        self.notifier.send_message(f"Auto-fixing ({classification.category})...")

        context = build_context_from_state(self.state)
        context.update(
            {
                "error_type": error_type,
                "error_message": error_message,
                "cell_index": cell_index,
            }
        )

        diagnosis = self.ai_provider.diagnose(
            cell_source=self.state.current_cell_source,
            traceback_text=tb_text,
            context=context,
        )

        if diagnosis is None:
            self.notifier.send_message("AI could not generate a fix. Skipping.")
            return

        self.mode_controller.record_cost(diagnosis.cost_usd)
        self.patch_manager.record_retry(cell_index)

        patch = self.patch_manager.create_patch(
            cell_index=cell_index,
            original_code=self.state.current_cell_source,
            diagnosis=diagnosis,
        )

        success = self.patch_manager.apply_patch(patch.patch_id)

        if success:
            self.notifier.send_message(
                f"<b>Auto-fixed!</b> ({diagnosis.provider_name})\n"
                f"{diagnosis.explanation}\n"
                f"Confidence: {diagnosis.confidence}"
            )
        else:
            self.notifier.send_message(
                "Auto-fix failed. The patch did not resolve the error.\nOriginal error preserved."
            )

    def _on_training_end(self, summary: dict) -> None:
        """Called when a training run finishes (from TrainingTracker)."""
        try:
            msg = format_training_complete(summary)
            keyboard = build_inline_keyboard(
                [
                    [
                        {"text": "📈 Final chart", "callback_data": "chart"},
                        {"text": "💾 Save to Drive", "callback_data": "save_drive"},
                    ],
                    [
                        {"text": "🔌 Disconnect GPU", "callback_data": "kill"},
                    ],
                ]
            )
            self.notifier.send_message(msg, reply_markup=keyboard)
        except Exception as e:
            logger.warning(f"[ColabTracker] Training end notification failed: {e}")

    def _on_notebook_complete(self, reason: str) -> None:
        try:
            gpu = self.gpu_monitor.get_stats()

            # Phase 2: include training summary if training was detected
            training_summary = None
            if self.training_tracker.metrics_history:
                training_summary = self.training_tracker._build_final_summary()

            completed, failed = self.state.snapshot_counts()
            msg = format_completion_notification(
                cells_total=completed + failed,
                cells_failed=failed,
                elapsed=self.state.elapsed_formatted(),
                gpu_name=gpu.name if gpu else None,
                gpu_memory=gpu.memory_used_formatted if gpu else None,
                auto_disconnect=self.settings.auto_disconnect,
                training_summary=training_summary,
            )

            # Phase 2: offer chart and save-to-drive alongside keep-alive
            keyboard = build_inline_keyboard(
                [
                    [
                        {"text": "📈 Chart", "callback_data": "chart"},
                        {"text": "💾 Save to Drive", "callback_data": "save_drive"},
                    ],
                    [
                        {"text": "🔌 Disconnect now", "callback_data": "kill"},
                        {"text": "⏸ Keep alive", "callback_data": "keepalive"},
                        {"text": "📊 Summary", "callback_data": "summary"},
                    ],
                ]
            )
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
