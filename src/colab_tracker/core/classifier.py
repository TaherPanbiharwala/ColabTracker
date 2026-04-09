import logging
import re
from dataclasses import dataclass

logger = logging.getLogger("colab_tracker")


@dataclass
class ErrorClassification:
    """Result of classifying an error."""

    error_type: str  # e.g. "ModuleNotFoundError"
    safety: str  # "safe" | "unsafe" | "unknown"
    category: str  # e.g. "missing_import", "cuda_oom", "syntax"
    auto_fixable: bool  # can we fix without user approval in auto mode?
    description: str  # human-readable explanation


# ═══════════════════════════════════════════════
# SAFE ERRORS — can be auto-fixed in "auto" mode
# ═══════════════════════════════════════════════

SAFE_RULES: list[dict] = [
    {
        "error_types": ["ModuleNotFoundError"],
        "category": "missing_module",
        "description": "Missing Python package — fixable with pip install",
    },
    {
        "error_types": ["ImportError"],
        "pattern": r"cannot import name|No module named",
        "category": "bad_import",
        "description": "Import error — wrong module path or missing package",
    },
    {
        "error_types": ["NameError"],
        "category": "undefined_name",
        "description": "Undefined variable — likely a typo or cell execution order issue",
    },
    {
        "error_types": ["SyntaxError"],
        "category": "syntax",
        "description": "Syntax error — missing colon, bracket, or quote",
    },
    {
        "error_types": ["IndentationError", "TabError"],
        "category": "indentation",
        "description": "Indentation error — fixable whitespace issue",
    },
    {
        "error_types": ["FileNotFoundError"],
        "category": "missing_file",
        "description": "File not found — wrong path or missing download step",
    },
    {
        "error_types": ["KeyError"],
        "category": "key_error",
        "description": "Dict key error — wrong key name or missing data",
    },
    {
        "error_types": ["TypeError"],
        "pattern": r"unsupported operand type|can only concatenate|argument|expected",
        "category": "type_mismatch",
        "description": "Type mismatch — fixable with type conversion",
    },
    {
        "error_types": ["AttributeError"],
        "pattern": r"has no attribute",
        "category": "bad_attribute",
        "description": "Wrong attribute name — likely a typo or API change",
    },
    {
        "error_types": ["IndexError"],
        "category": "index_error",
        "description": "Index out of range — wrong array index",
    },
]

# ════════════════════════════════════════════════════
# UNSAFE ERRORS — always require user approval
# ════════════════════════════════════════════════════

UNSAFE_PATTERNS: list[dict] = [
    {
        "pattern": r"CUDA|out of memory|OOM|device-side assert|CUBLAS",
        "category": "cuda_oom",
        "description": "GPU memory error — fix may change batch size or precision",
    },
    {
        "pattern": r"shape|size mismatch|mat1 and mat2|dimension|broadcast",
        "category": "shape_mismatch",
        "description": "Tensor shape mismatch — fix may change model architecture or data pipeline",
    },
    {
        "pattern": r"(?:loss|gradient).*(?:nan|inf|explod)|backward|autograd",
        "category": "training_logic",
        "description": "Training/gradient error — fix may change training logic or hyperparameters",
    },
    {
        "pattern": r"quota|credential|permission|token.*(?:expired|invalid)|billing|forbidden",
        "category": "auth_billing",
        "description": "Authentication or billing error — involves credentials or money",
    },
    {
        "pattern": r"(?:write|save|delete|remove|overwrite|rmtree).*(?:file|dir|path)",
        "category": "file_mutation",
        "description": "File operation error — fix may modify or delete files",
    },
    {
        "pattern": r"(?:connection|timeout|network|DNS|resolve).*(?:error|failed|refused)",
        "category": "network",
        "description": "Network error — may be transient, retry might fix it",
    },
]


class ErrorClassifier:
    """
    Classifies errors as safe (auto-fixable) or unsafe (needs approval).
    Runs BEFORE any LLM call to save API costs.
    """

    def classify(
        self,
        error_type: str,
        error_message: str,
        traceback_text: str = "",
    ) -> ErrorClassification:
        combined_text = f"{error_type}: {error_message}\n{traceback_text}"

        # Check unsafe patterns first (higher priority)
        for rule in UNSAFE_PATTERNS:
            if re.search(rule["pattern"], combined_text, re.IGNORECASE):
                return ErrorClassification(
                    error_type=error_type,
                    safety="unsafe",
                    category=rule["category"],
                    auto_fixable=False,
                    description=rule["description"],
                )

        # Check safe rules
        for rule in SAFE_RULES:
            if error_type in rule["error_types"]:
                if "pattern" in rule:
                    if re.search(rule["pattern"], combined_text, re.IGNORECASE):
                        return ErrorClassification(
                            error_type=error_type,
                            safety="safe",
                            category=rule["category"],
                            auto_fixable=True,
                            description=rule["description"],
                        )
                else:
                    return ErrorClassification(
                        error_type=error_type,
                        safety="safe",
                        category=rule["category"],
                        auto_fixable=True,
                        description=rule["description"],
                    )

        # Unknown — treat as unsafe to be safe
        return ErrorClassification(
            error_type=error_type,
            safety="unknown",
            category="unknown",
            auto_fixable=False,
            description="Unknown error type — requires human review",
        )
