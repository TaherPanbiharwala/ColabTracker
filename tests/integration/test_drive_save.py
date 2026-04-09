"""
Drive save integration: find_result_files() + save_results_to_drive() with
a temp directory standing in for /content/drive/MyDrive.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from colab_tracker.core.downloader import find_result_files, save_results_to_drive


@pytest.fixture
def fake_drive_root(tmp_path: Path):
    """Create a fake /content/drive/MyDrive structure under tmp_path."""
    drive_root = tmp_path / "drive"
    mydrive = drive_root / "MyDrive"
    mydrive.mkdir(parents=True)
    return drive_root


@pytest.fixture
def fake_result_files(tmp_path: Path):
    """Create some files at /content-like paths inside a temp directory."""
    content = tmp_path / "content"
    content.mkdir()
    (content / "model.pt").write_bytes(b"fake torch weights")
    (content / "history.csv").write_text("epoch,loss\n1,0.5\n")
    (content / "config.json").write_text('{"lr": 0.001}')
    return [
        str(content / "model.pt"),
        str(content / "history.csv"),
        str(content / "config.json"),
    ]


class TestFindResultFiles:
    def test_finds_files_by_pattern(self, tmp_path: Path):
        (tmp_path / "a.pt").write_bytes(b"x")
        (tmp_path / "b.csv").write_text("y")
        (tmp_path / "c.txt").write_text("z")  # not in default patterns
        files = find_result_files(
            patterns=[str(tmp_path / "*.pt"), str(tmp_path / "*.csv")]
        )
        assert len(files) == 2
        names = {os.path.basename(f) for f in files}
        assert names == {"a.pt", "b.csv"}

    def test_skips_directories(self, tmp_path: Path):
        (tmp_path / "real.pt").write_bytes(b"x")
        (tmp_path / "dir.pt").mkdir()
        files = find_result_files(patterns=[str(tmp_path / "*.pt")])
        assert len(files) == 1
        assert os.path.basename(files[0]) == "real.pt"


class TestSaveResultsToDrive:
    def test_creates_zip_with_files(
        self, tmp_path: Path, fake_drive_root: Path, fake_result_files: list[str]
    ):
        """
        Redirect the hard-coded "/content/drive/MyDrive" prefix into our
        tmp_path by patching os.makedirs and zipfile.ZipFile to translate
        any drive path they receive.
        """
        notifier = MagicMock()
        drive_prefix = "/content/drive/MyDrive"
        fake_prefix = str(fake_drive_root / "MyDrive")

        def redirect(p: str) -> str:
            return p.replace(drive_prefix, fake_prefix) if isinstance(p, str) else p

        real_makedirs = os.makedirs
        real_zipfile = zipfile.ZipFile

        def mk(path, *args, **kwargs):
            return real_makedirs(redirect(path), *args, **kwargs)

        def zf(path, *args, **kwargs):
            return real_zipfile(redirect(path), *args, **kwargs)

        with (
            patch(
                "colab_tracker.core.downloader._ensure_drive_mounted",
                return_value=True,
            ),
            patch("colab_tracker.core.downloader.os.makedirs", side_effect=mk),
            patch("colab_tracker.core.downloader.zipfile.ZipFile", side_effect=zf),
        ):
            ok = save_results_to_drive(
                notifier,
                drive_folder="TestResults",
                file_paths=fake_result_files,
            )

        assert ok is True
        results_dir = fake_drive_root / "MyDrive" / "TestResults"
        zips = list(results_dir.glob("*.zip"))
        assert len(zips) == 1
        with zipfile.ZipFile(zips[0]) as zf_check:
            names = set(zf_check.namelist())
            assert names == {"model.pt", "history.csv", "config.json"}

        sent = [c.args[0] for c in notifier.send_message.call_args_list]
        joined = " ".join(sent)
        assert "Saving" in joined
        assert "saved" in joined.lower()

    def test_no_files_sends_graceful_message(self):
        notifier = MagicMock()
        ok = save_results_to_drive(
            notifier, drive_folder="X", file_paths=[]
        )
        assert ok is False
        sent = " ".join(
            c.args[0] for c in notifier.send_message.call_args_list
        )
        assert "No output files" in sent
