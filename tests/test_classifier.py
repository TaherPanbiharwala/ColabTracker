from colab_tracker.core.classifier import ErrorClassifier


class TestErrorClassifier:
    def setup_method(self):
        self.classifier = ErrorClassifier()

    # ── Safe errors ──

    def test_module_not_found_is_safe(self):
        result = self.classifier.classify("ModuleNotFoundError", "No module named 'pandas'")
        assert result.safety == "safe"
        assert result.auto_fixable is True
        assert result.category == "missing_module"

    def test_import_error_with_pattern_is_safe(self):
        result = self.classifier.classify("ImportError", "cannot import name 'foo' from 'bar'")
        assert result.safety == "safe"
        assert result.category == "bad_import"

    def test_name_error_is_safe(self):
        result = self.classifier.classify("NameError", "name 'x' is not defined")
        assert result.safety == "safe"
        assert result.category == "undefined_name"

    def test_syntax_error_is_safe(self):
        result = self.classifier.classify("SyntaxError", "invalid syntax")
        assert result.safety == "safe"
        assert result.category == "syntax"

    def test_indentation_error_is_safe(self):
        result = self.classifier.classify("IndentationError", "unexpected indent")
        assert result.safety == "safe"
        assert result.category == "indentation"

    def test_file_not_found_is_safe(self):
        result = self.classifier.classify("FileNotFoundError", "No such file: 'data.csv'")
        assert result.safety == "safe"
        assert result.category == "missing_file"

    def test_key_error_is_safe(self):
        result = self.classifier.classify("KeyError", "'missing_key'")
        assert result.safety == "safe"
        assert result.category == "key_error"

    def test_type_error_with_pattern_is_safe(self):
        result = self.classifier.classify(
            "TypeError", "unsupported operand type(s) for +: 'int' and 'str'"
        )
        assert result.safety == "safe"
        assert result.category == "type_mismatch"

    def test_attribute_error_with_pattern_is_safe(self):
        result = self.classifier.classify(
            "AttributeError", "'NoneType' object has no attribute 'items'"
        )
        assert result.safety == "safe"
        assert result.category == "bad_attribute"

    def test_index_error_is_safe(self):
        result = self.classifier.classify("IndexError", "list index out of range")
        assert result.safety == "safe"
        assert result.category == "index_error"

    # ── Unsafe errors ──

    def test_cuda_oom_is_unsafe(self):
        result = self.classifier.classify(
            "RuntimeError", "CUDA out of memory. Tried to allocate 2.00 GiB"
        )
        assert result.safety == "unsafe"
        assert result.auto_fixable is False
        assert result.category == "cuda_oom"

    def test_shape_mismatch_is_unsafe(self):
        result = self.classifier.classify(
            "RuntimeError", "mat1 and mat2 shapes cannot be multiplied"
        )
        assert result.safety == "unsafe"
        assert result.category == "shape_mismatch"

    def test_training_logic_is_unsafe(self):
        result = self.classifier.classify(
            "RuntimeError", "loss is nan", traceback_text="backward() autograd"
        )
        assert result.safety == "unsafe"
        assert result.category == "training_logic"

    def test_auth_billing_is_unsafe(self):
        result = self.classifier.classify("PermissionError", "billing quota exceeded")
        assert result.safety == "unsafe"
        assert result.category == "auth_billing"

    def test_file_mutation_is_unsafe(self):
        result = self.classifier.classify(
            "OSError", "write failed to save file to path"
        )
        assert result.safety == "unsafe"
        assert result.category == "file_mutation"

    def test_network_is_unsafe(self):
        result = self.classifier.classify(
            "ConnectionError", "connection refused error"
        )
        assert result.safety == "unsafe"
        assert result.category == "network"

    # ── Priority and edge cases ──

    def test_unknown_error_is_not_auto_fixable(self):
        result = self.classifier.classify("WeirdCustomError", "something happened")
        assert result.safety == "unknown"
        assert result.auto_fixable is False
        assert result.category == "unknown"

    def test_unsafe_takes_priority_over_safe(self):
        """A TypeError with CUDA in the traceback should be unsafe."""
        result = self.classifier.classify(
            "TypeError",
            "unsupported operand type",
            traceback_text="CUDA error: device-side assert triggered",
        )
        assert result.safety == "unsafe"
        assert result.category == "cuda_oom"

    def test_import_error_without_pattern_is_not_classified_as_safe(self):
        """ImportError without the expected pattern is unknown."""
        result = self.classifier.classify("ImportError", "some other import issue")
        assert result.safety == "unknown"

    def test_traceback_text_used_for_classification(self):
        result = self.classifier.classify(
            "RuntimeError",
            "something went wrong",
            traceback_text="shape mismatch in dimension 0",
        )
        assert result.safety == "unsafe"
        assert result.category == "shape_mismatch"
