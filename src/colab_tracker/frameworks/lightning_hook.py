import logging
from typing import Any

from colab_tracker.core.tracker import TrainingMetrics

logger = logging.getLogger("colab_tracker")


def install_lightning_hook(tracker: Any) -> None:
    """
    Monkey-patch Lightning Trainer.fit() to inject a ColabTracker callback.
    Supports both 'lightning' (>=2.0) and 'pytorch_lightning' (<2.0).
    """
    import colab_tracker.frameworks as fw

    # Support both lightning>=2.0 and pytorch_lightning<2.0
    lightning = None
    try:
        import lightning as _lightning  # type: ignore[import]

        lightning = _lightning
    except ImportError:
        pass

    if lightning is None:
        try:
            import pytorch_lightning as _lightning  # type: ignore[import]

            lightning = _lightning
        except ImportError:
            pass

    if lightning is None:
        logger.warning("[ColabTracker] PyTorch Lightning not found, skipping hook")
        return

    if "lightning.Trainer.fit" in fw._patches_applied:
        return

    original_fit = lightning.Trainer.fit

    class _ColabTrackerLightningCallback(lightning.Callback):
        def on_train_epoch_end(
            self, trainer: Any, pl_module: Any
        ) -> None:
            logs = trainer.logged_metrics
            tracker.report(
                TrainingMetrics(
                    epoch=trainer.current_epoch + 1,
                    total_epochs=trainer.max_epochs,
                    loss=_get_metric(logs, ["train_loss", "loss"]),
                    val_loss=_get_metric(logs, ["val_loss"]),
                    accuracy=_get_metric(logs, ["train_acc", "acc"]),
                    val_accuracy=_get_metric(logs, ["val_acc"]),
                )
            )

        def on_fit_end(self, trainer: Any, pl_module: Any) -> None:
            tracker.report_training_end()

    def patched_fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        callbacks = list(kwargs.get("callbacks") or [])
        if not any(isinstance(cb, _ColabTrackerLightningCallback) for cb in callbacks):
            callbacks.append(_ColabTrackerLightningCallback())
        kwargs["callbacks"] = callbacks
        return original_fit(self, *args, **kwargs)

    lightning.Trainer.fit = patched_fit
    fw._patches_applied["lightning.Trainer.fit"] = original_fit
    logger.debug("[ColabTracker] Lightning Trainer.fit() patched")


def _get_metric(logs: dict, keys: list) -> Any:
    """Try multiple metric key names, return first match as float or None."""
    for key in keys:
        val = logs.get(key)
        if val is not None:
            try:
                return float(val)
            except (TypeError, ValueError):
                pass
    return None
