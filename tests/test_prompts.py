from unittest.mock import MagicMock

from colab_tracker.ai.prompts import (
    SYSTEM_PROMPT,
    build_context_from_state,
    build_user_prompt,
)


class TestSystemPrompt:
    def test_contains_json_instruction(self):
        assert "JSON" in SYSTEM_PROMPT

    def test_contains_required_keys(self):
        assert "fixed_code" in SYSTEM_PROMPT
        assert "explanation" in SYSTEM_PROMPT
        assert "confidence" in SYSTEM_PROMPT


class TestBuildUserPrompt:
    def test_basic_prompt(self):
        prompt = build_user_prompt(
            cell_source="x = 1 / 0",
            traceback_text="ZeroDivisionError: division by zero",
            error_type="ZeroDivisionError",
            error_message="division by zero",
        )
        assert "x = 1 / 0" in prompt
        assert "ZeroDivisionError" in prompt
        assert "division by zero" in prompt

    def test_truncation_cell_source(self):
        long_code = "x = 1\n" * 1000  # way longer than 3000 chars
        prompt = build_user_prompt(cell_source=long_code, traceback_text="err")
        assert len(prompt) < len(long_code)

    def test_truncation_traceback(self):
        long_tb = "Error line\n" * 500
        prompt = build_user_prompt(cell_source="x=1", traceback_text=long_tb)
        assert len(prompt) < len(long_tb)

    def test_imports_included_when_provided(self):
        prompt = build_user_prompt(
            cell_source="x=1",
            traceback_text="err",
            imports="import numpy, import pandas",
        )
        assert "IMPORTS" in prompt
        assert "numpy" in prompt

    def test_imports_excluded_when_empty(self):
        prompt = build_user_prompt(cell_source="x=1", traceback_text="err", imports="")
        assert "IMPORTS" not in prompt

    def test_variables_included_when_provided(self):
        prompt = build_user_prompt(
            cell_source="x=1", traceback_text="err", variables="model, optimizer"
        )
        assert "VARIABLES" in prompt

    def test_cell_index_included(self):
        prompt = build_user_prompt(cell_source="x=1", traceback_text="err", cell_index=5)
        assert "cell 5" in prompt


class TestBuildContextFromState:
    def test_extracts_imports(self):
        state = MagicMock()
        cell1 = MagicMock()
        cell1.success = True
        cell1.source = "import numpy as np\nimport pandas as pd"
        state.cell_history = [cell1]

        context = build_context_from_state(state)
        assert "import numpy as np" in context["imports"]
        assert "import pandas as pd" in context["imports"]

    def test_extracts_variables(self):
        state = MagicMock()
        cell1 = MagicMock()
        cell1.success = True
        cell1.source = "model = create_model()\noptimizer = Adam()"
        state.cell_history = [cell1]

        context = build_context_from_state(state)
        assert "model" in context["variables"]
        assert "optimizer" in context["variables"]

    def test_skips_failed_cells(self):
        state = MagicMock()
        cell1 = MagicMock()
        cell1.success = False
        cell1.source = "import nonexistent"
        state.cell_history = [cell1]

        context = build_context_from_state(state)
        assert context["imports"] == ""

    def test_empty_history(self):
        state = MagicMock()
        state.cell_history = []

        context = build_context_from_state(state)
        assert context["imports"] == ""
        assert context["variables"] == ""
