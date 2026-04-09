from unittest.mock import MagicMock, patch

from colab_tracker.ai.provider import DiagnosisResult
from colab_tracker.control.actions import PatchManager
from colab_tracker.control.modes import ModeController
from colab_tracker.core.state import SharedState


def _make_diagnosis():
    return DiagnosisResult(
        fixed_code="print('fixed')",
        explanation="Fixed the print statement",
        confidence="high",
        provider_name="groq",
        model_used="llama-3.3-70b",
    )


class TestPatchManager:
    def setup_method(self):
        self.state = SharedState()
        self.notifier = MagicMock()
        self.mode_controller = ModeController("auto")
        self.pm = PatchManager(
            state=self.state,
            notifier=self.notifier,
            mode_controller=self.mode_controller,
            max_retries=2,
        )

    def test_create_patch_stores_in_pending(self):
        diagnosis = _make_diagnosis()
        patch = self.pm.create_patch(
            cell_index=1, original_code="print('broken'", diagnosis=diagnosis
        )
        assert patch.patch_id in self.pm.pending_patches
        assert patch.fixed_code == "print('fixed')"
        assert patch.applied is False

    def test_create_patch_increments_id(self):
        diagnosis = _make_diagnosis()
        p1 = self.pm.create_patch(1, "code1", diagnosis)
        p2 = self.pm.create_patch(2, "code2", diagnosis)
        assert p1.patch_id != p2.patch_id

    def test_apply_patch_success(self):
        diagnosis = _make_diagnosis()
        record = self.pm.create_patch(1, "old_code", diagnosis)

        mock_ip = MagicMock()
        mock_result = MagicMock()
        mock_result.success = True
        mock_ip.run_cell.return_value = mock_result

        with patch("IPython.get_ipython", return_value=mock_ip):
            success = self.pm.apply_patch(record.patch_id)

        assert success is True
        assert record.patch_id not in self.pm.pending_patches
        assert len(self.pm.patch_history) == 1
        assert self.pm.patch_history[0].success is True

    def test_apply_patch_failure(self):
        diagnosis = _make_diagnosis()
        patch_record = self.pm.create_patch(1, "old_code", diagnosis)

        mock_ip = MagicMock()
        mock_result = MagicMock()
        mock_result.success = False
        mock_ip.run_cell.return_value = mock_result

        with patch("IPython.get_ipython", return_value=mock_ip):
            success = self.pm.apply_patch(patch_record.patch_id)

        assert success is False
        assert self.pm.patch_history[0].success is False

    def test_apply_patch_not_found(self):
        success = self.pm.apply_patch("nonexistent")
        assert success is False

    def test_apply_patch_no_ipython(self):
        diagnosis = _make_diagnosis()
        patch_record = self.pm.create_patch(1, "old_code", diagnosis)

        with patch("IPython.get_ipython", return_value=None):
            success = self.pm.apply_patch(patch_record.patch_id)

        assert success is False

    def test_reject_patch(self):
        diagnosis = _make_diagnosis()
        patch_record = self.pm.create_patch(1, "old_code", diagnosis)
        patch_id = patch_record.patch_id

        self.pm.reject_patch(patch_id)

        assert patch_id not in self.pm.pending_patches
        assert len(self.pm.patch_history) == 1
        assert self.pm.patch_history[0].applied is False
        assert self.pm.patch_history[0].success is None

    def test_can_retry_within_limit(self):
        assert self.pm.can_retry(0) is True
        self.pm.record_retry(0)
        assert self.pm.can_retry(0) is True
        self.pm.record_retry(0)
        assert self.pm.can_retry(0) is False  # hit limit of 2

    def test_can_retry_different_cells_independent(self):
        self.pm.record_retry(0)
        self.pm.record_retry(0)
        assert self.pm.can_retry(0) is False
        assert self.pm.can_retry(1) is True  # different cell

    def test_get_diff(self):
        diagnosis = _make_diagnosis()
        patch_record = self.pm.create_patch(1, "print('old')", diagnosis)

        diff = self.pm.get_diff(patch_record.patch_id)
        assert diff is not None
        assert "old" in diff
        assert "fixed" in diff

    def test_get_diff_not_found(self):
        assert self.pm.get_diff("nonexistent") is None

    def test_get_diff_from_history(self):
        diagnosis = _make_diagnosis()
        patch_record = self.pm.create_patch(1, "print('old')", diagnosis)
        patch_id = patch_record.patch_id
        self.pm.reject_patch(patch_id)

        diff = self.pm.get_diff(patch_id)
        assert diff is not None

    def test_get_history_summary_empty(self):
        summary = self.pm.get_history_summary()
        assert "No patches" in summary

    def test_get_history_summary_with_records(self):
        diagnosis = _make_diagnosis()
        patch_record = self.pm.create_patch(1, "old", diagnosis)
        self.pm.reject_patch(patch_record.patch_id)

        summary = self.pm.get_history_summary()
        assert "Cell 1" in summary
