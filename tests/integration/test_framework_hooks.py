"""
Framework hook integration: install_hooks() with fake ML modules + the
PyTorch stdout parser exercised end-to-end through tracker.report().
"""

from __future__ import annotations

import contextlib
import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def clean_frameworks():
    """Ensure _patches_applied is clean before and after each test."""
    import colab_tracker.frameworks as fw

    fw._patches_applied.clear()
    yield
    for v in list(fw._patches_applied.values()):
        if hasattr(v, "stop"):
            with contextlib.suppress(Exception):
                v.stop()
    fw._patches_applied.clear()


def _make_tracker_stub() -> MagicMock:
    """Minimal tracker that just records report() calls."""
    t = MagicMock()
    t.reports = []
    t.report = MagicMock(side_effect=lambda m: t.reports.append(m))
    t.report_training_end = MagicMock()
    return t


class TestKerasHookInstall:
    def test_patches_model_fit(self):
        from colab_tracker.frameworks.keras_hook import install_keras_hook

        # Build a fake keras with the minimum surface install_keras_hook needs
        fake_keras = ModuleType("keras")
        fake_keras.callbacks = ModuleType("keras.callbacks")

        class FakeCallback:
            def __init__(self) -> None:
                self.params = {}

        fake_keras.callbacks.Callback = FakeCallback

        original_fit = MagicMock(name="original_fit")

        class FakeModel:
            fit = original_fit

        fake_keras.Model = FakeModel

        with patch.dict(sys.modules, {"keras": fake_keras}):
            tracker = _make_tracker_stub()
            install_keras_hook(tracker)

            import colab_tracker.frameworks as fw

            assert "keras.Model.fit" in fw._patches_applied
            # The original was saved (not the patched version)
            assert fw._patches_applied["keras.Model.fit"] is original_fit
            # Model.fit was replaced
            assert FakeModel.fit is not original_fit


class TestHFHookInstall:
    def test_patches_trainer_train(self):
        from colab_tracker.frameworks.hf_hook import install_hf_hook

        fake_tf = ModuleType("transformers")

        class FakeTrainerCallback:
            pass

        class FakeTrainerControl:
            pass

        class FakeTrainerState:
            pass

        class FakeTrainingArguments:
            pass

        original_train = MagicMock(name="original_train")

        class FakeTrainer:
            train = original_train

        fake_tf.Trainer = FakeTrainer
        fake_tf.TrainerCallback = FakeTrainerCallback
        fake_tf.TrainerControl = FakeTrainerControl
        fake_tf.TrainerState = FakeTrainerState
        fake_tf.TrainingArguments = FakeTrainingArguments

        with patch.dict(sys.modules, {"transformers": fake_tf}):
            tracker = _make_tracker_stub()
            install_hf_hook(tracker)

            import colab_tracker.frameworks as fw

            assert "transformers.Trainer.train" in fw._patches_applied
            assert fw._patches_applied["transformers.Trainer.train"] is original_train
            assert FakeTrainer.train is not original_train


class TestDetectFrameworkPriority:
    def test_huggingface_priority_over_pytorch(self):
        from colab_tracker.frameworks import detect_framework

        fake_tf = ModuleType("transformers")
        fake_tf.Trainer = MagicMock()
        with patch.dict(
            sys.modules,
            {"transformers": fake_tf, "torch": MagicMock()},
        ):
            assert detect_framework() == "huggingface"


class TestPyTorchStdoutParser:
    """End-to-end: install parser, write a metric line to stdout, verify
    tracker.report was called with parsed values."""

    def test_parses_epoch_loss_line(self):
        from colab_tracker.frameworks.pytorch_hook import install_pytorch_hook

        tracker = _make_tracker_stub()
        tracker.state = MagicMock()

        install_pytorch_hook(tracker)
        try:
            print("Epoch [5/10], Loss: 0.4231, Acc: 87.2%")
        finally:
            from colab_tracker.frameworks import remove_hooks

            remove_hooks()

        # The parser should have called report() with the parsed metrics
        assert len(tracker.reports) >= 1, (
            f"expected at least one report, got {tracker.reports}"
        )
        m = tracker.reports[-1]
        assert m.loss == pytest.approx(0.4231)
        assert m.epoch == 5
        assert m.total_epochs == 10

    def test_remove_hooks_restores_stdout(self):
        from colab_tracker.frameworks import remove_hooks
        from colab_tracker.frameworks.pytorch_hook import install_pytorch_hook

        original_stdout = sys.stdout
        tracker = _make_tracker_stub()
        tracker.state = MagicMock()

        install_pytorch_hook(tracker)
        assert sys.stdout is not original_stdout  # was replaced

        remove_hooks()
        assert sys.stdout is original_stdout  # was restored
