import html
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from colab_tracker.ai.provider import DiagnosisResult
    from colab_tracker.control.actions import PatchRecord
    from colab_tracker.core.classifier import ErrorClassification


def escape(text: str) -> str:
    """Escape text for Telegram HTML mode. Quotes escaped for safety in tracebacks."""
    return html.escape(str(text), quote=True)


def truncate_traceback(tb_text: str, max_length: int = 2500) -> str:
    """Truncate keeping first and last portions. Preserves error type at end."""
    if len(tb_text) <= max_length:
        return tb_text
    half = max_length // 2
    return tb_text[:half] + "\n\n... (truncated) ...\n\n" + tb_text[-half:]


def split_message(text: str, max_length: int = 4096) -> list[str]:
    """Split a message into chunks that fit Telegram's 4096-char limit.

    Avoids splitting inside an open ``<pre>`` block — Telegram's HTML parser
    rejects chunks with unmatched tags. If the chosen split point falls
    inside an open pre-block, back off to just before the opening tag.
    """
    if len(text) <= max_length:
        return [text]

    chunks = []
    while text:
        if len(text) <= max_length:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, max_length)
        if split_at == -1 or split_at < max_length // 2:
            split_at = max_length

        # If we're about to split inside an unclosed <pre> block, back off
        # to just before the opening <pre> tag so the chunk has balanced
        # tags. `count` includes occurrences up to split_at.
        head = text[:split_at]
        opens = head.count("<pre>")
        closes = head.count("</pre>")
        if opens > closes:
            last_open = head.rfind("<pre>")
            if last_open > 0:
                split_at = last_open
            # If the only <pre> starts at position 0, we can't back off
            # without an empty chunk — fall through and accept the imbalance;
            # it will at worst render as literal text, not an exception.

        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")
    return chunks


def format_error_notification(
    cell_index: int,
    error_type: str,
    error_message: str,
    traceback_text: str,
) -> str:
    tb_escaped = escape(truncate_traceback(traceback_text))
    return (
        f"🔴 <b>Error in cell {cell_index}</b>\n"
        f"<b>{escape(error_type)}</b>: {escape(str(error_message)[:200])}\n\n"
        f"<pre>{tb_escaped}</pre>"
    )


def format_completion_notification(
    cells_total: int,
    cells_failed: int,
    elapsed: str,
    gpu_name: Optional[str] = None,
    gpu_memory: Optional[str] = None,
    auto_disconnect: bool = True,
    training_summary: Optional[dict] = None,
) -> str:
    lines = [
        "✅ <b>Notebook finished</b>",
        f"Cells: {cells_total} run | Errors: {cells_failed}",
        f"Duration: {elapsed}",
    ]
    if gpu_name:
        gpu_line = f"GPU: {escape(gpu_name)}"
        if gpu_memory:
            gpu_line += f" ({escape(gpu_memory)})"
        lines.append(gpu_line)

    # Include training summary if training was detected this session
    if training_summary:
        lines.append("")
        if training_summary.get("final_loss") is not None:
            lines.append(f"📊 Final loss: {training_summary['final_loss']:.4f}")
        if training_summary.get("best_loss") is not None:
            lines.append(
                f"Best loss: {training_summary['best_loss']:.4f} "
                f"(epoch {training_summary['best_loss_epoch']})"
            )
        if training_summary.get("final_accuracy") is not None:
            acc = training_summary["final_accuracy"]
            if acc <= 1.0:
                acc *= 100
            lines.append(f"Accuracy: {acc:.1f}%")

    if auto_disconnect:
        lines.append("\nAuto-disconnect in 5 minutes if no response.")
    return "\n".join(lines)


def format_status(
    cells_completed: int,
    cells_failed: int,
    elapsed: str,
    is_executing: bool,
    gpu_name: Optional[str] = None,
    gpu_memory: Optional[str] = None,
    gpu_util: Optional[int] = None,
) -> str:
    status = "executing cell" if is_executing else "idle"
    lines = [
        "📋 <b>ColabTracker status</b>",
        f"State: {status}",
        f"Cells completed: {cells_completed}",
        f"Errors: {cells_failed}",
        f"Elapsed: {elapsed}",
    ]
    if gpu_name:
        gpu_line = f"GPU: {escape(gpu_name)}"
        if gpu_memory:
            gpu_line += f" | {escape(gpu_memory)}"
        if gpu_util is not None:
            gpu_line += f" | {gpu_util}% util"
        lines.append(gpu_line)
    return "\n".join(lines)


def format_summary(summary: dict) -> str:
    lines = [
        "📊 <b>Session summary</b>",
        f"Total cells: {summary['cells_total']}",
        f"Successful: {summary['cells_success']} | Failed: {summary['cells_failed']}",
        f"Duration: {summary['elapsed']}",
    ]
    if summary["errors"]:
        lines.append("\n<b>Errors:</b>")
        for err in summary["errors"][:10]:
            lines.append(f"  Cell {err['cell']}: {escape(err['type'] or 'Unknown')}")
    return "\n".join(lines)


def format_error_with_classification(
    cell_index: int,
    error_type: str,
    error_message: str,
    traceback_text: str,
    classification: "ErrorClassification",
) -> str:
    """Format error notification with safety classification."""
    safety_icons = {"safe": "SAFE", "unsafe": "UNSAFE", "unknown": "UNKNOWN"}
    safety_display = safety_icons.get(classification.safety, "UNKNOWN")
    tb_escaped = escape(truncate_traceback(traceback_text))

    return (
        f"<b>Error in cell {cell_index}</b>\n"
        f"<b>{escape(error_type)}</b>: {escape(str(error_message)[:200])}\n"
        f"Safety: {safety_display} — {escape(classification.description)}\n\n"
        f"<pre>{tb_escaped}</pre>"
    )


def format_patch_proposal(
    patch: "PatchRecord",
    diagnosis: "DiagnosisResult",
) -> str:
    """Format a proposed fix for Telegram."""
    provider_display = diagnosis.provider_name
    cost_display = f" (${diagnosis.cost_usd:.4f})" if diagnosis.cost_usd > 0 else " (free)"

    return (
        f"<b>Proposed fix</b> — {escape(provider_display)}{cost_display}\n"
        f"Confidence: <b>{diagnosis.confidence}</b>\n\n"
        f"{escape(diagnosis.explanation)}\n\n"
        f"<pre>{escape(diagnosis.fixed_code[:2000])}</pre>"
    )


def format_diff(diff_text: str) -> str:
    """Format a unified diff for Telegram."""
    return f"<b>Changes:</b>\n<pre>{escape(diff_text[:3000])}</pre>"


def format_startup(gpu_name: Optional[str] = None, gpu_memory: Optional[str] = None) -> str:
    lines = [
        "🟢 <b>ColabTracker active</b>",
        "Monitoring all cells.",
    ]
    if gpu_name:
        gpu_line = f"GPU: {escape(gpu_name)}"
        if gpu_memory:
            gpu_line += f" ({escape(gpu_memory)})"
        lines.append(gpu_line)
    lines.append("\nCommands: /status /stop /kill /metrics /chart /save /help")
    return "\n".join(lines)


# ── Phase 2: Training formatters ─────────────────────────────────────────────


def format_training_update(
    metrics: Any,
    elapsed: str,
    eta: Optional[str] = None,
    gpu_stats: Any = None,
) -> str:
    """Format a periodic training progress update."""
    lines = ["📊 <b>Training progress</b>"]

    if metrics.epoch is not None:
        epoch_str = f"Epoch: {metrics.epoch}"
        if metrics.total_epochs:
            pct = int(metrics.epoch / metrics.total_epochs * 100)
            epoch_str += f"/{metrics.total_epochs} ({pct}%)"
        lines.append(epoch_str)

    metric_parts = []
    if metrics.loss is not None:
        metric_parts.append(f"Loss: {metrics.loss:.4f}")
    if metrics.val_loss is not None:
        metric_parts.append(f"Val: {metrics.val_loss:.4f}")
    if metrics.accuracy is not None:
        acc = metrics.accuracy * 100 if metrics.accuracy <= 1.0 else metrics.accuracy
        metric_parts.append(f"Acc: {acc:.1f}%")
    if metrics.val_accuracy is not None:
        val_acc = (
            metrics.val_accuracy * 100 if metrics.val_accuracy <= 1.0 else metrics.val_accuracy
        )
        metric_parts.append(f"Val Acc: {val_acc:.1f}%")
    if metric_parts:
        lines.append(" | ".join(metric_parts))

    time_parts = [f"Elapsed: {elapsed}"]
    if eta:
        time_parts.append(f"ETA: {eta}")
    lines.append(" | ".join(time_parts))

    if gpu_stats:
        # Escape GPU strings — a weird GPU name with <>& chars from nvidia-smi
        # would otherwise break Telegram's HTML parser. utilization_pct is
        # an int, no escaping needed.
        lines.append(
            f"GPU: {escape(gpu_stats.memory_used_formatted)} | {gpu_stats.utilization_pct}% util"
        )

    return "\n".join(lines)


def format_anomaly_alert(anomaly: Any) -> str:
    """Format an anomaly detection alert."""
    severity_emoji = {"critical": "🔴", "warning": "⚠️", "info": "ℹ️"}
    emoji = severity_emoji.get(anomaly.severity.value, "⚠️")
    return f"{emoji} <b>{escape(anomaly.title)}</b>\n\n{escape(anomaly.description)}"


def format_training_complete(summary: dict) -> str:
    """Format the training completion message."""
    lines = ["🎓 <b>Training complete!</b>"]

    if summary.get("final_loss") is not None:
        loss_line = f"Final loss: {summary['final_loss']:.4f}"
        if summary.get("best_loss") is not None:
            loss_line += f" | Best: {summary['best_loss']:.4f} (epoch {summary['best_loss_epoch']})"
        lines.append(loss_line)

    if summary.get("final_accuracy") is not None:
        acc = summary["final_accuracy"]
        if acc <= 1.0:
            acc *= 100
        lines.append(f"Accuracy: {acc:.1f}%")

    if summary.get("duration"):
        lines.append(f"Duration: {summary['duration']}")

    lines.append(f"Epochs: {summary.get('total_epochs', '?')}")

    return "\n".join(lines)
