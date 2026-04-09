from colab_tracker.control.modes import ModeController, PatchMode


class TestModeController:
    def test_initial_mode_notify(self):
        mc = ModeController("notify")
        assert mc.mode == PatchMode.NOTIFY

    def test_initial_mode_suggest(self):
        mc = ModeController("suggest")
        assert mc.mode == PatchMode.SUGGEST

    def test_initial_mode_auto(self):
        mc = ModeController("auto")
        assert mc.mode == PatchMode.AUTO

    def test_set_mode_valid(self):
        mc = ModeController("notify")
        result = mc.set_mode("auto")
        assert mc.mode == PatchMode.AUTO
        assert "auto" in result

    def test_set_mode_invalid(self):
        mc = ModeController("notify")
        result = mc.set_mode("invalid_mode")
        assert mc.mode == PatchMode.NOTIFY  # unchanged
        assert "Unknown" in result

    def test_should_use_ai_notify(self):
        mc = ModeController("notify")
        assert mc.should_use_ai() is False

    def test_should_use_ai_suggest(self):
        mc = ModeController("suggest")
        assert mc.should_use_ai() is True

    def test_should_use_ai_auto(self):
        mc = ModeController("auto")
        assert mc.should_use_ai() is True

    def test_should_auto_apply_safe_in_auto(self):
        mc = ModeController("auto")
        assert mc.should_auto_apply(is_safe=True) is True

    def test_should_not_auto_apply_unsafe_in_auto(self):
        mc = ModeController("auto")
        assert mc.should_auto_apply(is_safe=False) is False

    def test_should_not_auto_apply_in_suggest(self):
        mc = ModeController("suggest")
        assert mc.should_auto_apply(is_safe=True) is False

    def test_should_not_auto_apply_in_notify(self):
        mc = ModeController("notify")
        assert mc.should_auto_apply(is_safe=True) is False

    def test_record_cost(self):
        mc = ModeController("notify")
        mc.record_cost(0.001)
        mc.record_cost(0.002)
        assert mc._daily_cost == 0.003

    def test_record_fix_success(self):
        mc = ModeController("notify")
        mc.record_fix(success=True)
        assert mc._fix_count == 1
        assert mc._fix_success_count == 1

    def test_record_fix_failure(self):
        mc = ModeController("notify")
        mc.record_fix(success=False)
        assert mc._fix_count == 1
        assert mc._fix_success_count == 0

    def test_get_cost_summary_format(self):
        mc = ModeController("notify")
        mc.record_cost(0.0042)
        mc.record_fix(success=True)
        summary = mc.get_cost_summary()
        assert "$0.0042" in summary
        assert "1" in summary

    def test_get_mode_display(self):
        mc = ModeController("suggest")
        display = mc.get_mode_display()
        assert "suggest" in display
        assert "approve" in display.lower() or "reject" in display.lower()
