from typing import Any, Optional

from colab_tracker.core.tracker import TrainingMetrics


def manual_log(
    tracker: Any,
    epoch: Optional[int] = None,
    loss: Optional[float] = None,
    accuracy: Optional[float] = None,
    val_loss: Optional[float] = None,
    val_accuracy: Optional[float] = None,
    learning_rate: Optional[float] = None,
    step: Optional[int] = None,
    total_epochs: Optional[int] = None,
    total_steps: Optional[int] = None,
    **extras: Any,
) -> None:
    """
    Handle colab_tracker.log() calls from user's custom training loop.
    Converts kwargs to TrainingMetrics and reports to tracker.
    """
    metrics = TrainingMetrics(
        epoch=epoch,
        total_epochs=total_epochs,
        step=step,
        total_steps=total_steps,
        loss=loss,
        val_loss=val_loss,
        accuracy=accuracy,
        val_accuracy=val_accuracy,
        learning_rate=learning_rate,
        extras=dict(extras),
    )
    tracker.report(metrics)
