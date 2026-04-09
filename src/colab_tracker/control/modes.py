import logging
from enum import Enum

logger = logging.getLogger("colab_tracker")


class PatchMode(Enum):
    NOTIFY = "notify"  # show error on Telegram, no AI
    SUGGEST = "suggest"  # send to AI, show fix, wait for approval
    AUTO = "auto"  # auto-fix safe errors, approval for unsafe


class ModeController:
    """Manages the current patching mode and decides what to do with each error."""

    def __init__(self, initial_mode: str = "notify") -> None:
        self.mode = PatchMode(initial_mode)
        self._daily_cost: float = 0.0
        self._daily_cost_cap: float = 0.0  # 0 = no cap
        self._fix_count: int = 0
        self._fix_success_count: int = 0

    def set_mode(self, mode_str: str) -> str:
        """Change mode. Returns confirmation message."""
        try:
            self.mode = PatchMode(mode_str.lower())
            return f"Mode set to <b>{self.mode.value}</b>"
        except ValueError:
            modes = ", ".join(m.value for m in PatchMode)
            return f"Unknown mode. Available: {modes}"

    def should_use_ai(self) -> bool:
        """Should we send errors to the AI provider?"""
        return self.mode in (PatchMode.SUGGEST, PatchMode.AUTO)

    def should_auto_apply(self, is_safe: bool) -> bool:
        """Should we auto-apply the fix without asking the user?"""
        return self.mode == PatchMode.AUTO and is_safe

    def record_cost(self, cost_usd: float) -> None:
        """Track spending for /cost command."""
        self._daily_cost += cost_usd

    def record_fix(self, success: bool) -> None:
        """Track fix attempts for stats."""
        self._fix_count += 1
        if success:
            self._fix_success_count += 1

    def get_cost_summary(self) -> str:
        """Format cost summary for /cost command."""
        return (
            f"<b>AI spending today</b>\n"
            f"Total: ${self._daily_cost:.4f}\n"
            f"Fixes attempted: {self._fix_count}\n"
            f"Fixes successful: {self._fix_success_count}"
        )

    def get_mode_display(self) -> str:
        """Format current mode for /mode command."""
        descriptions = {
            PatchMode.NOTIFY: "Errors shown on Telegram. No AI involvement.",
            PatchMode.SUGGEST: "AI suggests fixes. You approve or reject.",
            PatchMode.AUTO: "Safe errors auto-fixed. Unsafe errors need your OK.",
        }
        lines = [f"Current mode: <b>{self.mode.value}</b>"]
        lines.append(descriptions[self.mode])
        lines.append("\nSwitch: /mode &lt;notify|suggest|auto&gt;")
        return "\n".join(lines)
