
from colab_tracker.ai.json_parser import extract_json, validate_diagnosis


class TestExtractJson:
    def test_direct_json(self):
        text = '{"fixed_code": "print(1)", "explanation": "fix", "confidence": "high"}'
        result = extract_json(text)
        assert result is not None
        assert result["fixed_code"] == "print(1)"

    def test_json_in_code_fences(self):
        text = '```json\n{"fixed_code": "x=1", "explanation": "fix", "confidence": "high"}\n```'
        result = extract_json(text)
        assert result is not None
        assert result["fixed_code"] == "x=1"

    def test_json_in_plain_fences(self):
        text = '```\n{"fixed_code": "x=1", "explanation": "fix", "confidence": "high"}\n```'
        result = extract_json(text)
        assert result is not None
        assert result["fixed_code"] == "x=1"

    def test_json_with_preamble(self):
        text = 'Here is the fix:\n{"fixed_code": "y=2", "explanation": "fix", "confidence": "low"}'
        result = extract_json(text)
        assert result is not None
        assert result["fixed_code"] == "y=2"

    def test_json_with_trailing_comma(self):
        text = '{"fixed_code": "x=1", "explanation": "fix", "confidence": "high",}'
        result = extract_json(text)
        assert result is not None
        assert result["fixed_code"] == "x=1"

    def test_nested_json(self):
        text = '{"fixed_code": "d = {\\"a\\": 1}", "explanation": "fix", "confidence": "high"}'
        result = extract_json(text)
        assert result is not None
        assert "a" in result["fixed_code"]

    def test_empty_input_returns_none(self):
        assert extract_json("") is None
        assert extract_json("   ") is None

    def test_non_json_returns_none(self):
        assert extract_json("This is not JSON at all") is None

    def test_json_array_returns_none(self):
        """We only want dicts, not arrays."""
        assert extract_json("[1, 2, 3]") is None

    def test_json_with_postamble(self):
        text = (
            '{"fixed_code": "z=3", "explanation": "fix", "confidence": "medium"}'
            "\nHope this helps!"
        )
        result = extract_json(text)
        assert result is not None
        assert result["fixed_code"] == "z=3"


class TestValidateDiagnosis:
    def test_valid_diagnosis(self):
        data = {"fixed_code": "x=1", "explanation": "fixed it", "confidence": "high"}
        assert validate_diagnosis(data) is True

    def test_missing_fixed_code(self):
        data = {"explanation": "fixed it", "confidence": "high"}
        assert validate_diagnosis(data) is False

    def test_missing_explanation(self):
        data = {"fixed_code": "x=1", "confidence": "high"}
        assert validate_diagnosis(data) is False

    def test_missing_confidence(self):
        data = {"fixed_code": "x=1", "explanation": "fixed it"}
        assert validate_diagnosis(data) is False

    def test_invalid_confidence_corrected(self):
        data = {"fixed_code": "x=1", "explanation": "fixed it", "confidence": "very_high"}
        assert validate_diagnosis(data) is True
        assert data["confidence"] == "medium"
