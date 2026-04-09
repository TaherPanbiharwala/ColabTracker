"""
Prompt templates for error diagnosis.

These must work equally well across ALL providers:
Groq, Gemini, Cerebras, OpenRouter, DeepSeek, Mistral, OpenAI, Claude, Ollama.

Rules:
- No XML tags (Claude-specific)
- No "json" keyword in system prompt for providers that don't support response_format
- Keep prompts short — free tiers have small context limits
- Ask for JSON output explicitly and clearly
"""

from typing import Any

SYSTEM_PROMPT = """\
You are an expert Python debugger for Jupyter/Colab notebooks.
Given a failing code cell and its error traceback, provide a minimal targeted fix.

RULES:
1. Return ONLY a JSON object. No markdown, no explanation outside JSON, no code fences.
2. JSON keys: "fixed_code", "explanation", "confidence"
3. "fixed_code" = the complete corrected cell code (not a diff, the full cell)
4. "explanation" = one sentence explaining what you changed and why
5. "confidence" = "high", "medium", or "low"
6. Make MINIMAL changes. Fix only what is broken.
7. If the fix requires a new import or pip install, include it at the top of the cell.
8. Preserve ALL original variable names, function signatures, comments, and logic.
9. NEVER change model architecture, hyperparameters, batch size, or training logic \
unless that IS the bug.
10. If you are not sure about the fix, set confidence to "low".

RESPOND WITH ONLY THE JSON OBJECT. NO OTHER TEXT."""


def build_user_prompt(
    cell_source: str,
    traceback_text: str,
    error_type: str = "",
    error_message: str = "",
    imports: str = "",
    variables: str = "",
    packages: str = "",
    cell_index: int = 0,
) -> str:
    """Build the user message for error diagnosis. Kept short for free tier limits."""
    # Truncate long inputs
    cell_source = cell_source[:3000]
    traceback_text = traceback_text[:2000]
    imports = imports[:500]
    variables = variables[:500]

    parts = [
        f"ERROR TYPE: {error_type}: {error_message}",
        "",
        f"FAILING CODE (cell {cell_index}):",
        "```python",
        cell_source,
        "```",
        "",
        "TRACEBACK:",
        "```",
        traceback_text,
        "```",
    ]

    if imports:
        parts.extend(["", f"IMPORTS IN NOTEBOOK: {imports}"])
    if variables:
        parts.extend(["", f"DEFINED VARIABLES: {variables}"])
    if packages:
        parts.extend(["", f"INSTALLED PACKAGES: {packages}"])

    parts.extend(["", "Provide the corrected code as JSON."])
    return "\n".join(parts)


def build_context_from_state(state: Any) -> dict:
    """Extract notebook context from SharedState for the diagnosis prompt."""
    imports: set = set()
    variables: set = set()

    for cell in state.cell_history:
        if not cell.success:
            continue
        source = cell.source
        for line in source.split("\n"):
            stripped = line.strip()
            if stripped.startswith("import ") or stripped.startswith("from "):
                imports.add(stripped)
        for line in source.split("\n"):
            stripped = line.strip()
            if "=" in stripped and not stripped.startswith("#"):
                var_name = stripped.split("=")[0].strip()
                if var_name.isidentifier():
                    variables.add(var_name)

    return {
        "imports": ", ".join(sorted(imports)[:20]),
        "variables": ", ".join(sorted(variables)[:30]),
        "packages": "",
    }
