import html
from typing import Optional


def escape(text: str) -> str:
    """Escape text for Telegram HTML mode. Quotes escaped for safety in tracebacks."""
    return html.escape(str(text), quote=True)


def code_block(text: str) -> str:
    return f"<pre>{escape(text)}</pre>"


def bold(text: str) -> str:
    return f"<b>{escape(text)}</b>"


def truncate_traceback(tb_text: str, max_length: int = 2500) -> str:
    """Truncate keeping first and last portions. Preserves error type at end."""
    if len(tb_text) <= max_length:
        return tb_text
    half = max_length // 2
    return tb_text[:half] + "\n\n... (truncated) ...\n\n" + tb_text[-half:]


def split_message(text: str, max_length: int = 4096) -> list[str]:
    """Split a message into chunks that fit Telegram's 4096-char limit."""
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
) -> str:
    lines = [
        "✅ <b>Notebook finished</b>",
        f"Cells: {cells_total} run | Errors: {cells_failed}",
        f"Duration: {elapsed}",
    ]
    if gpu_name:
        gpu_line = f"GPU: {gpu_name}"
        if gpu_memory:
            gpu_line += f" ({gpu_memory})"
        lines.append(gpu_line)
    if auto_disconnect:
        lines.append("\nWill auto-disconnect GPU in 5 minutes unless you tap Keep alive.")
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
        gpu_line = f"GPU: {gpu_name}"
        if gpu_memory:
            gpu_line += f" | {gpu_memory}"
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


def format_startup(gpu_name: Optional[str] = None, gpu_memory: Optional[str] = None) -> str:
    lines = [
        "🟢 <b>ColabTracker active</b>",
        "Monitoring all cells.",
    ]
    if gpu_name:
        gpu_line = f"GPU: {gpu_name}"
        if gpu_memory:
            gpu_line += f" ({gpu_memory})"
        lines.append(gpu_line)
    lines.append("\nCommands: /status /stop /kill /newchat /help")
    return "\n".join(lines)
