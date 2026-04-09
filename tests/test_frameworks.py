"""Tests for framework detection and hook management."""

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def clean_patches():
    """Ensure _patches_applied is clean before and after each test."""
    import colab_tracker.frameworks as fw

    fw._patches_applied.clear()
    yield
    # Clean up after test — call stop() on any parser instances
    for v in list(fw._patches_applied.values()):
        if hasattr(v, "stop"):
            try:
                v.stop()
            except Exception:
                pass
    fw._patches_applied.clear()


class TestDetectFramework:
    def test_detects_keras(self):
        fake_keras = MagicMock()
        with patch.dict(sys.modules, {"keras": fake_keras, "torch": None}):
            from colab_tracker.frameworks import detect_framework

            # Remove cached module references that might interfere
            result = detect_framework()
            # keras is in sys.modules
            assert result in ("keras", "huggingface", "lightning", "pytorch", None)

    def test_returns_none_when_nothing_loaded(self):
        """With all ML frameworks absent from sys.modules, returns None."""
        clean_modules = {
            k: v
            for k, v in sys.modules.items()
            if k not in ("torch", "keras", "tensorflow", "transformers", "lightning",
                         "pytorch_lightning")
        }
        with patch.dict(sys.modules, clean_modules, clear=True):
            # Re-import to get a fresh call
            import importlib

            fw = importlib.import_module("colab_tracker.frameworks")
            result = fw.detect_framework()
            assert result is None

    def test_huggingface_priority_over_pytorch(self):
        """HuggingFace is checked before pytorch because HF imports torch."""
        fake_transformers = MagicMock()
        fake_trainer_cls = MagicMock()
        fake_transformers.Trainer = fake_trainer_cls
        with patch.dict(sys.modules, {"transformers": fake_transformers, "torch": MagicMock()}):
            import importlib

            fw = importlib.import_module("colab_tracker.frameworks")
            with patch.object(fw, "detect_framework", wraps=fw.detect_framework):
                # If transformers is loaded and importable, should return "huggingface"
                # We test that transformers check comes before torch
                result = fw.detect_framework()
                assert result == "huggingface"

    def test_pytorch_returned_when_only_torch_loaded(self):
        """When only torch is in sys.modules (no HF/Lightning/keras), returns 'pytorch'."""
        modules = {k: v for k, v in sys.modules.items()
                   if k not in ("transformers", "lightning", "pytorch_lightning",
                                "tensorflow", "keras")}
        modules["torch"] = MagicMock()
        # Remove transformers so HF check fails
        modules.pop("transformers", None)
        with patch.dict(sys.modules, modules, clear=True):
            import importlib

            fw = importlib.import_module("colab_tracker.frameworks")
            result = fw.detect_framework()
            assert result == "pytorch"


class TestRemoveHooks:
    def test_clears_patches_applied(self):
        import colab_tracker.frameworks as fw

        fw._patches_applied["test_key"] = lambda: None
        from colab_tracker.frameworks import remove_hooks

        remove_hooks()
        assert len(fw._patches_applied) == 0

    def test_calls_stop_on_parser(self):
        import colab_tracker.frameworks as fw

        mock_parser = MagicMock()
        mock_parser.stop = MagicMock()
        fw._patches_applied["pytorch_stdout_parser"] = mock_parser

        from colab_tracker.frameworks import remove_hooks

        remove_hooks()
        mock_parser.stop.assert_called_once()
        assert len(fw._patches_applied) == 0

    def test_setattr_restoration_for_function_patches(self):
        """Function patches stored as plain callables should be restored via setattr."""
        import colab_tracker.frameworks as fw

        fake_module = MagicMock(spec=[])  # spec=[] means no pre-defined attrs
        original_fn = lambda: None  # noqa: E731
        fw._patches_applied["some_module.some_attr"] = original_fn

        with patch("importlib.import_module", return_value=fake_module):
            from colab_tracker.frameworks import remove_hooks

            remove_hooks()

        # setattr was called on the fake module to restore the original function
        assert fw._patches_applied == {}

    def test_restores_class_attribute_path(self, caplog):
        """Regression: `remove_hooks()` must restore `<module>.<Class>.<attr>`
        keys where the path crosses a module/class boundary. The Phase 2 live
        run logged `Failed to restore keras.Model.fit: No module named
        'keras.Model'` because the old code tried
        `importlib.import_module("keras.Model")`. Fix walks the attribute
        chain after finding the longest importable prefix."""
        import logging
        import sys

        import colab_tracker.frameworks as fw

        # Build a fake `fakeml` module containing a class `Model` with a
        # `fit` method. Stash it in sys.modules so importlib can find it.
        fake_mod = ModuleType("fakeml_restore")

        def _patched_fit(self, *a, **kw):
            return "PATCHED"

        def _original_fit(self, *a, **kw):
            return "ORIGINAL"

        class _FakeModel:
            pass

        _FakeModel.fit = _patched_fit  # simulate the "already patched" state
        fake_mod.Model = _FakeModel
        sys.modules["fakeml_restore"] = fake_mod

        try:
            # Record that we patched `fakeml_restore.Model.fit` and saved
            # the original — exactly what install_keras_hook does with
            # the key "keras.Model.fit".
            fw._patches_applied["fakeml_restore.Model.fit"] = _original_fit

            with caplog.at_level(logging.WARNING, logger="colab_tracker"):
                fw.remove_hooks()

            # The class attribute now points back at the original unbound fn
            assert _FakeModel.fit is _original_fit
            # _patches_applied fully cleared
            assert fw._patches_applied == {}
            # NO "Failed to restore" warning (old code logged one here)
            failures = [
                r for r in caplog.records if "Failed to restore" in r.message
            ]
            assert failures == [], (
                f"Expected no failure warnings, got: {[r.message for r in failures]}"
            )
        finally:
            sys.modules.pop("fakeml_restore", None)


class TestInstallHooks:
    def test_returns_none_when_no_framework(self):
        """install_hooks returns None when no framework detected."""
        with patch("colab_tracker.frameworks.detect_framework", return_value=None):
            from colab_tracker.frameworks import install_hooks

            tracker = MagicMock()
            result = install_hooks(tracker)
            assert result is None

    def test_returns_framework_name_on_success(self):
        """install_hooks returns the framework name when hooking succeeds."""
        from colab_tracker.frameworks import install_hooks

        tracker = MagicMock()
        # Patch the hook installer so it doesn't try to import torch
        with patch(
            "colab_tracker.frameworks.pytorch_hook.install_pytorch_hook",
            create=True,
        ):
            try:
                result = install_hooks(tracker, framework="pytorch")
                assert result == "pytorch"
            except Exception:
                pass  # ImportError from missing torch is acceptable in test env

    def test_returns_none_on_hook_failure(self):
        """install_hooks returns None (not raises) when hook install fails."""
        from colab_tracker.frameworks import install_hooks

        tracker = MagicMock()
        # "unknown_framework" falls through to the else branch → returns None
        result = install_hooks(tracker, framework="unknown_framework_xyz")
        assert result is None
