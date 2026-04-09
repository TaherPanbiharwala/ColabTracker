import logging
from typing import Any

from colab_tracker.core.tracker import TrainingMetrics

logger = logging.getLogger("colab_tracker")


def install_hf_hook(tracker: Any) -> None:
    """Monkey-patch transformers.Trainer.train() to inject ColabTracker callback."""
    import colab_tracker.frameworks as fw

    try:
        from transformers import (  # type: ignore[import]
            Trainer,
            TrainerCallback,
            TrainerControl,
            TrainerState,
            TrainingArguments,
        )
    except ImportError:
        logger.warning("[ColabTracker] transformers not found, skipping hook")
        return

    if "transformers.Trainer.train" in fw._patches_applied:
        return

    original_train = Trainer.train

    class _ColabTrackerHFCallback(TrainerCallback):
        def on_log(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            logs: Any = None,
            **kwargs: Any,
        ) -> None:
            logs = logs or {}
            tracker.report(
                TrainingMetrics(
                    epoch=int(state.epoch) if state.epoch else None,
                    total_epochs=(
                        int(args.num_train_epochs) if args.num_train_epochs else None
                    ),
                    step=state.global_step,
                    total_steps=state.max_steps,
                    loss=logs.get("loss"),
                    val_loss=logs.get("eval_loss"),
                    accuracy=logs.get("eval_accuracy"),
                    learning_rate=logs.get("learning_rate"),
                )
            )

        def on_train_end(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            **kwargs: Any,
        ) -> None:
            tracker.report_training_end()

        def on_evaluate(
            self,
            args: TrainingArguments,
            state: TrainerState,
            control: TrainerControl,
            metrics: Any = None,
            **kwargs: Any,
        ) -> None:
            if metrics:
                tracker.report(
                    TrainingMetrics(
                        epoch=int(state.epoch) if state.epoch else None,
                        total_epochs=(
                            int(args.num_train_epochs)
                            if args.num_train_epochs
                            else None
                        ),
                        step=state.global_step,
                        val_loss=metrics.get("eval_loss"),
                        val_accuracy=metrics.get("eval_accuracy"),
                    )
                )

    def patched_train(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not any(
            isinstance(cb, _ColabTrackerHFCallback)
            for cb in self.callback_handler.callbacks
        ):
            self.add_callback(_ColabTrackerHFCallback())
        return original_train(self, *args, **kwargs)

    Trainer.train = patched_train
    fw._patches_applied["transformers.Trainer.train"] = original_train
    logger.debug("[ColabTracker] HuggingFace Trainer.train() patched")
