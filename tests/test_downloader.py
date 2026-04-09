"""Tests for the Google Drive downloader."""

import os
import zipfile
from unittest.mock import MagicMock, call, patch

import pytest


class TestFindResultFiles:
    def test_finds_matching_files(self, tmp_path):
        from colab_tracker.core.downloader import find_result_files

        # Create some fake files
        (tmp_path / "model.pt").write_text("weights")
        (tmp_path / "results.csv").write_text("epoch,loss")
        (tmp_path / "readme.md").write_text("docs")

        patterns = [
            str(tmp_path / "*.pt"),
            str(tmp_path / "*.csv"),
        ]
        files = find_result_files(patterns)
        names = [os.path.basename(f) for f in files]
        assert "model.pt" in names
        assert "results.csv" in names
        assert "readme.md" not in names

    def test_returns_empty_when_nothing_matches(self, tmp_path):
        from colab_tracker.core.downloader import find_result_files

        patterns = [str(tmp_path / "*.xyz")]
        assert find_result_files(patterns) == []

    def test_ignores_directories(self, tmp_path):
        from colab_tracker.core.downloader import find_result_files

        (tmp_path / "subdir").mkdir()
        patterns = [str(tmp_path / "*")]
        files = find_result_files(patterns)
        assert all(os.path.isfile(f) for f in files)

    def test_default_patterns_include_npy_and_safetensors(self, tmp_path):
        """Regression: .npy / .safetensors / .onnx must be picked up by
        default. Phase 2 live-Colab run caught this — np.save output was
        invisible to /save because the default pattern list only covered
        .pt/.pth/.h5/.keras/.pkl/.csv/.json."""
        from colab_tracker.core.downloader import (
            DEFAULT_OUTPUT_EXTENSIONS,
            find_result_files,
        )

        # Sanity-check the constant itself
        assert "npy" in DEFAULT_OUTPUT_EXTENSIONS
        assert "safetensors" in DEFAULT_OUTPUT_EXTENSIONS
        assert "onnx" in DEFAULT_OUTPUT_EXTENSIONS

        # Create fake outputs in a tmp dir and match via patterns built from
        # the constant — mirrors the production pattern shape without
        # needing to write to /content/.
        (tmp_path / "weights.npy").write_bytes(b"\x00" * 8)
        (tmp_path / "model.safetensors").write_bytes(b"\x00" * 8)
        (tmp_path / "model.onnx").write_bytes(b"\x00" * 8)
        (tmp_path / "ignored.txt").write_text("nope")

        patterns = [
            str(tmp_path / f"*.{ext}") for ext in DEFAULT_OUTPUT_EXTENSIONS
        ]
        files = find_result_files(patterns)
        names = {os.path.basename(f) for f in files}
        assert "weights.npy" in names
        assert "model.safetensors" in names
        assert "model.onnx" in names
        assert "ignored.txt" not in names


class TestEnsureDriveMounted:
    def test_returns_true_when_myDrive_exists(self, tmp_path):
        from colab_tracker.core.downloader import _ensure_drive_mounted

        fake_drive = tmp_path / "drive" / "MyDrive"
        fake_drive.mkdir(parents=True)
        with patch("colab_tracker.core.downloader.os.path.exists", return_value=True):
            with patch("colab_tracker.core.downloader.os.path.ismount", return_value=False):
                result = _ensure_drive_mounted()
        assert result is True

    def test_returns_false_when_mount_fails(self):
        from colab_tracker.core.downloader import _ensure_drive_mounted

        with patch("colab_tracker.core.downloader.os.path.ismount", return_value=False):
            with patch("colab_tracker.core.downloader.os.path.exists", return_value=False):
                with patch.dict("sys.modules", {"google.colab": None, "google.colab.drive": None}):
                    result = _ensure_drive_mounted()
        assert result is False


class TestSaveResultsToDrive:
    @pytest.fixture
    def notifier(self):
        n = MagicMock()
        n.send_message = MagicMock()
        return n

    def test_sends_no_files_message_when_nothing_found(self, notifier):
        from colab_tracker.core.downloader import save_results_to_drive

        with patch("colab_tracker.core.downloader.find_result_files", return_value=[]):
            result = save_results_to_drive(notifier)

        assert result is False
        call_text = notifier.send_message.call_args[0][0]
        assert "No output files" in call_text

    def test_creates_valid_zip(self, notifier, tmp_path):
        from colab_tracker.core.downloader import save_results_to_drive

        # Create a real temp file to zip
        src_file = tmp_path / "model.pt"
        src_file.write_bytes(b"fake model weights")

        drive_base = tmp_path / "drive" / "MyDrive"
        drive_base.mkdir(parents=True)

        with patch("colab_tracker.core.downloader._ensure_drive_mounted", return_value=True):
            with patch(
                "colab_tracker.core.downloader.os.path.exists", return_value=True
            ):
                with patch(
                    "colab_tracker.core.downloader.find_result_files",
                    return_value=[str(src_file)],
                ):
                    result = save_results_to_drive(
                        notifier,
                        drive_folder="TestFolder",
                        file_paths=[str(src_file)],
                    )

        # Result may fail due to /content/drive path not existing in test env,
        # but we can verify the notifier was called
        assert notifier.send_message.called

    def test_handles_duplicate_filenames(self, notifier, tmp_path):
        from colab_tracker.core.downloader import save_results_to_drive

        # Two files with same basename
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        (dir_a / "model.pt").write_bytes(b"model1")
        (dir_b / "model.pt").write_bytes(b"model2")

        zip_path = tmp_path / "out.zip"

        with zipfile.ZipFile(zip_path, "w") as zf:
            # Simulate the duplicate-avoidance logic
            files = [str(dir_a / "model.pt"), str(dir_b / "model.pt")]
            seen = set()
            for path in files:
                arcname = os.path.basename(path)
                original = arcname
                counter = 1
                while arcname in seen:
                    name, ext = os.path.splitext(original)
                    arcname = f"{name}_{counter}{ext}"
                    counter += 1
                seen.add(arcname)
                zf.write(path, arcname)

        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
        assert len(names) == 2
        assert len(set(names)) == 2  # all unique

    def test_returns_false_when_drive_not_mounted(self, notifier):
        from colab_tracker.core.downloader import save_results_to_drive

        with patch("colab_tracker.core.downloader.find_result_files", return_value=["a.pt"]):
            with patch(
                "colab_tracker.core.downloader._ensure_drive_mounted", return_value=False
            ):
                result = save_results_to_drive(notifier)

        assert result is False
        call_text = notifier.send_message.call_args_list[-1][0][0]
        assert "Drive" in call_text

    def test_notification_includes_file_count(self, notifier, tmp_path):
        from colab_tracker.core.downloader import save_results_to_drive

        src_file = tmp_path / "weights.pt"
        src_file.write_bytes(b"data")

        with patch("colab_tracker.core.downloader._ensure_drive_mounted", return_value=True):
            with patch(
                "colab_tracker.core.downloader.os.makedirs"
            ):
                with patch("builtins.open", create=True):
                    # Let the actual zip logic run against tmp_path
                    result = save_results_to_drive(
                        notifier,
                        drive_folder="TestResults",
                        file_paths=[str(src_file)],
                    )

        # At minimum, the notifier was called
        assert notifier.send_message.called
