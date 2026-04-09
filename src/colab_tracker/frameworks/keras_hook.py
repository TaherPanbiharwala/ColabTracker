import logging
from typing import Any

from colab_tracker.core.tracker import TrainingMetrics

logger = logging.getLogger("colab_tracker")


def install_keras_hook(tracker: Any) -> None:
    """
    Monkey-patch keras.Model.fit() to auto-inject a ColabTracker callback.
    Works with both tf.keras and standalone keras.
    """
    import colab_tracker.frameworks as fw

    # Find the right keras module (standalone keras takes priority)
    keras = None
    try:
        import keras as _keras

        keras = _keras
    except ImportError:
        pass

    if keras is None:
        try:
            import tensorflow.keras as _keras  # type: ignore[import]

            keras = _keras
        except (ImportError, AttributeError):
            pass

    if keras is None:
        logger.warning("[ColabTracker] Keras not found, skipping hook")
        return

    # Don't patch twice
    if "keras.Model.fit" in fw._patches_applied:
        return

    original_fit = keras.Model.fit

    class _ColabTrackerCallback(keras.callbacks.Callback):
        """Injected automatically into model.fit()."""

        def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
            logs = logs or {}
            tracker.report(
                TrainingMetrics(
                    epoch=epoch + 1,  # Keras is 0-indexed
                    total_epochs=self.params.get("epochs"),
                    loss=logs.get("loss"),
                    val_loss=logs.get("val_loss"),
                    accuracy=logs.get("accuracy") or logs.get("acc"),
                    val_accuracy=logs.get("val_accuracy") or logs.get("val_acc"),
                    learning_rate=logs.get("lr"),
                )
            )

        def on_train_end(self, logs: Any = None) -> None:
            tracker.report_training_end()

    def patched_fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        callbacks = list(kwargs.get("callbacks") or [])
        # Avoid double-injection if user calls fit() multiple times
        if not any(isinstance(cb, _ColabTrackerCallback) for cb in callbacks):
            callbacks.append(_ColabTrackerCallback())
        kwargs["callbacks"] = callbacks
        return original_fit(self, *args, **kwargs)

    keras.Model.fit = patched_fit
    fw._patches_applied["keras.Model.fit"] = original_fit
    logger.debug("[ColabTracker] Keras model.fit() patched")
