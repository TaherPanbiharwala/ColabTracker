import json
import logging
import re
from typing import Optional

logger = logging.getLogger("colab_tracker")


def extract_json(text: str) -> Optional[dict]:
    """
    Extract a JSON object from LLM output, handling common issues:
    - Markdown code fences (```json ... ```)
    - Preamble/postamble text around the JSON
    - Single quotes instead of double quotes
    - Trailing commas
    """
    if not text or not text.strip():
        return None

    # Strategy 1: direct parse
    parsed = _try_parse(text.strip())
    if parsed:
        return parsed

    # Strategy 2: strip markdown fences
    stripped = _strip_code_fences(text)
    if stripped != text:
        parsed = _try_parse(stripped)
        if parsed:
            return parsed

    # Strategy 3: find JSON object boundaries with brace matching
    extracted = _extract_json_block(text)
    if extracted:
        parsed = _try_parse(extracted)
        if parsed:
            return parsed

    # Strategy 4: fix common issues and retry
    cleaned = _fix_common_issues(stripped or text)
    parsed = _try_parse(cleaned)
    if parsed:
        return parsed

    logger.warning(f"[ColabTracker] Could not parse JSON from LLM output: {text[:200]}...")
    return None


def validate_diagnosis(data: dict) -> bool:
    """Check that the parsed JSON has the required fields."""
    required = {"fixed_code", "explanation", "confidence"}
    if not all(key in data for key in required):
        logger.warning(
            f"[ColabTracker] Diagnosis missing required fields. "
            f"Got: {list(data.keys())}, need: {required}"
        )
        return False
    if data["confidence"] not in ("high", "medium", "low"):
        data["confidence"] = "medium"
    return True


def _try_parse(text: str) -> Optional[dict]:
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, TypeError):
        pass
    return None


def _strip_code_fences(text: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers."""
    pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def _extract_json_block(text: str) -> Optional[str]:
    """Find the first {...} block using brace matching."""
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escape_next = False

    for i in range(start, len(text)):
        char = text[i]

        if escape_next:
            escape_next = False
            continue

        if char == "\\":
            escape_next = True
            continue

        if char == '"' and not escape_next:
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    return None


def _fix_common_issues(text: str) -> str:
    """Fix common JSON issues from LLM output."""
    # Remove trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)
    # Replace single quotes with double quotes only if no double quotes exist
    if '"' not in text and "'" in text:
        text = text.replace("'", '"')
    return text
