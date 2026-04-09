import difflib
import logging
from dataclasses import dataclass
from typing import Any, Optional

from colab_tracker.ai.provider import DiagnosisResult

logger = logging.getLogger("colab_tracker")


@dataclass
class PatchRecord:
    """Record of a patch attempt for history and rollback."""

    patch_id: str
    cell_index: int
    original_code: str
    fixed_code: str
    explanation: str
    confidence: str
    provider: str
    applied: bool = False
    success: Optional[bool] = None
    error_on_apply: Optional[str] = None


class PatchManager:
    """Manages pending patches, application, retry, and rollback."""

    def __init__(
        self,
        state: Any,
        notifier: Any,
        mode_controller: Any,
        max_retries: int = 2,
    ) -> None:
        self.state = state
        self.notifier = notifier
        self.mode_controller = mode_controller
        self.max_retries = max_retries
        self.pending_patches: dict = {}  # patch_id -> PatchRecord
        self.patch_history: list = []  # all PatchRecords
        self._retry_counts: dict = {}  # cell_index -> retry count
        self._next_id: int = 0

    def create_patch(
        self,
        cell_index: int,
        original_code: str,
        diagnosis: DiagnosisResult,
    ) -> PatchRecord:
        """Create a PatchRecord from a DiagnosisResult."""
        self._next_id += 1
        patch_id = f"p{self._next_id}"

        record = PatchRecord(
            patch_id=patch_id,
            cell_index=cell_index,
            original_code=original_code,
            fixed_code=diagnosis.fixed_code,
            explanation=diagnosis.explanation,
            confidence=diagnosis.confidence,
            provider=diagnosis.provider_name,
        )
        self.pending_patches[patch_id] = record
        return record

    def apply_patch(self, patch_id: str) -> bool:
        """Apply a pending patch by executing the fixed code. Returns True on success."""
        record = self.pending_patches.get(patch_id)
        if record is None:
            logger.warning(f"[ColabTracker] Patch {patch_id} not found")
            return False

        try:
            from IPython import get_ipython

            ip = get_ipython()
        except Exception:
            ip = None

        if ip is None:
            logger.warning("[ColabTracker] IPython not available for patch application")
            return False

        try:
            result = ip.run_cell(record.fixed_code)
            record.applied = True
            record.success = result.success

            if result.success:
                self.mode_controller.record_fix(success=True)
                logger.debug(f"[ColabTracker] Patch {patch_id} applied successfully")
            else:
                record.error_on_apply = "Cell executed but reported failure"
                self.mode_controller.record_fix(success=False)
                logger.debug(f"[ColabTracker] Patch {patch_id} applied but cell failed")

            self.patch_history.append(record)
            self.pending_patches.pop(patch_id, None)
            return result.success

        except Exception as e:
            record.applied = True
            record.success = False
            record.error_on_apply = str(e)
            self.patch_history.append(record)
            self.pending_patches.pop(patch_id, None)
            self.mode_controller.record_fix(success=False)
            logger.warning(f"[ColabTracker] Patch {patch_id} execution error: {e}")
            return False

    def reject_patch(self, patch_id: str) -> None:
        """User rejected the patch — discard it."""
        record = self.pending_patches.pop(patch_id, None)
        if record:
            record.applied = False
            record.success = None
            self.patch_history.append(record)

    def can_retry(self, cell_index: int) -> bool:
        """Check if we haven't exceeded retry limit for this cell."""
        count = self._retry_counts.get(cell_index, 0)
        return count < self.max_retries

    def record_retry(self, cell_index: int) -> None:
        """Increment retry counter for a cell."""
        self._retry_counts[cell_index] = self._retry_counts.get(cell_index, 0) + 1

    def get_diff(self, patch_id: str) -> Optional[str]:
        """Generate a human-readable diff between original and fixed code."""
        record = self.pending_patches.get(patch_id)
        if record is None:
            for r in self.patch_history:
                if r.patch_id == patch_id:
                    record = r
                    break
        if record is None:
            return None

        original_lines = record.original_code.splitlines()
        fixed_lines = record.fixed_code.splitlines()

        diff_lines = list(
            difflib.unified_diff(
                original_lines,
                fixed_lines,
                fromfile="original",
                tofile="fixed",
                lineterm="",
            )
        )
        return "\n".join(diff_lines) if diff_lines else "(no differences found)"

    def get_history_summary(self, limit: int = 10) -> str:
        """Format patch history for /history command."""
        if not self.patch_history:
            return "No patches applied yet."

        lines = [f"<b>Patch history</b> (last {min(limit, len(self.patch_history))})\n"]
        for record in self.patch_history[-limit:]:
            if record.success:
                status = "+"
            elif record.applied:
                status = "x"
            else:
                status = "-"
            lines.append(
                f"{status} Cell {record.cell_index} — "
                f"{record.confidence} confidence ({record.provider})"
            )
            lines.append(f"   {record.explanation[:80]}")

        return "\n".join(lines)
