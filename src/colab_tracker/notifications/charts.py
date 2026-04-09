import contextlib
import io
import logging
from typing import Any, Optional

logger = logging.getLogger("colab_tracker")


def generate_training_chart(metrics_history: list) -> Optional[bytes]:
    """
    Generate a loss/accuracy chart as PNG bytes.
    Returns None if not enough data or matplotlib not available.
    """
    if len(metrics_history) < 2:
        return None

    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend — MUST be before pyplot import
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("[ColabTracker] matplotlib not available for chart generation")
        return None

    fig = None
    try:
        # Extract data series
        epochs = []
        losses = []
        val_losses = []
        accuracies = []

        for m in metrics_history:
            epoch = m.epoch if m.epoch is not None else (len(epochs) + 1)
            epochs.append(epoch)
            losses.append(m.loss)
            val_losses.append(m.val_loss)
            accuracies.append(m.accuracy)

        has_val_loss = any(v is not None for v in val_losses)
        has_accuracy = any(v is not None for v in accuracies)
        num_plots = 1 + (1 if has_accuracy else 0)

        fig, axes = plt.subplots(1, num_plots, figsize=(5 * num_plots, 4))
        if num_plots == 1:
            axes = [axes]

        # ── Loss plot ──
        ax = axes[0]
        valid_losses = [(e, v) for e, v in zip(epochs, losses) if v is not None]
        if valid_losses:
            e_vals, l_vals = zip(*valid_losses)
            ax.plot(e_vals, l_vals, "b-o", markersize=3, linewidth=1.5, label="Train loss")

        if has_val_loss:
            valid_vl = [(e, v) for e, v in zip(epochs, val_losses) if v is not None]
            if valid_vl:
                e_vals, v_vals = zip(*valid_vl)
                ax.plot(
                    e_vals, v_vals, "r--s", markersize=3, linewidth=1.5, label="Val loss"
                )

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Loss")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # ── Accuracy plot ──
        if has_accuracy:
            ax2 = axes[1]
            valid_acc = [(e, a) for e, a in zip(epochs, accuracies) if a is not None]
            if valid_acc:
                e_vals, a_vals = zip(*valid_acc)
                # Convert 0–1 range to percentage
                if all(v <= 1.0 for v in a_vals):
                    a_vals = [v * 100 for v in a_vals]
                ax2.plot(
                    e_vals, a_vals, "g-o", markersize=3, linewidth=1.5, label="Accuracy"
                )
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Accuracy (%)")
            ax2.set_title("Accuracy")
            ax2.legend(fontsize=9)
            ax2.grid(True, alpha=0.3)

        plt.suptitle("ColabTracker — Training Progress", fontsize=11, y=1.02)
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(
            buf, format="png", dpi=120, bbox_inches="tight",
            facecolor="white", edgecolor="none",
        )
        buf.seek(0)
        return buf.getvalue()

    except Exception as e:
        logger.warning(f"[ColabTracker] Chart generation failed: {e}")
        return None
    finally:
        # Always close the figure — matplotlib figures are large and leak
        # memory if an exception fires between savefig() and plt.close().
        if fig is not None:
            with contextlib.suppress(Exception):
                plt.close(fig)


def generate_gpu_card(gpu_stats: Any) -> Optional[bytes]:
    """
    Generate a visual GPU stats card as PNG bytes.
    Shows memory bar, utilization bar, and GPU name.
    """
    if gpu_stats is None:
        return None

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("[ColabTracker] matplotlib not available for GPU card")
        return None

    fig = None
    try:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")

        # Title (gpu_stats.name comes from nvidia-smi; matplotlib text rendering
        # handles the raw string, no HTML escape needed here)
        ax.text(0.2, 3.4, f"GPU: {gpu_stats.name}", fontsize=13, fontweight="bold")

        # Memory bar
        ax.text(0.2, 2.5, "Memory:", fontsize=10, va="center")
        mem_pct = gpu_stats.memory_pct / 100
        ax.barh(2.5, mem_pct * 6, height=0.4, left=2.0, color="#4A90D9", alpha=0.8)
        ax.barh(2.5, 6, height=0.4, left=2.0, color="#E0E0E0", alpha=0.3)
        ax.text(
            8.2, 2.5, gpu_stats.memory_used_formatted, fontsize=9, va="center"
        )

        # Utilization bar
        ax.text(0.2, 1.5, "Utilization:", fontsize=10, va="center")
        util_pct = gpu_stats.utilization_pct / 100
        color = (
            "#4CAF50" if util_pct < 0.8 else "#FF9800" if util_pct < 0.95 else "#F44336"
        )
        ax.barh(1.5, util_pct * 6, height=0.4, left=2.0, color=color, alpha=0.8)
        ax.barh(1.5, 6, height=0.4, left=2.0, color="#E0E0E0", alpha=0.3)
        ax.text(8.2, 1.5, f"{gpu_stats.utilization_pct}%", fontsize=9, va="center")

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(
            buf, format="png", dpi=120, bbox_inches="tight",
            facecolor="white", edgecolor="none",
        )
        buf.seek(0)
        return buf.getvalue()

    except Exception as e:
        logger.warning(f"[ColabTracker] GPU card generation failed: {e}")
        return None
    finally:
        if fig is not None:
            with contextlib.suppress(Exception):
                plt.close(fig)
