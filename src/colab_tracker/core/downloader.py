import glob as _glob
import logging
import os
import zipfile
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger("colab_tracker")

# Default glob patterns for common ML output files in Colab.
# Single source of truth: extensions live in DEFAULT_OUTPUT_EXTENSIONS so the
# "No output files found" error message can't drift out of sync with the
# actual patterns being searched.
DEFAULT_OUTPUT_EXTENSIONS = (
    "pt",
    "pth",
    "h5",
    "keras",
    "pkl",
    "csv",
    "json",
    "npy",
    "safetensors",
    "onnx",
    "bin",
    "yaml",
    "yml",
)

DEFAULT_OUTPUT_PATTERNS = [
    *[f"/content/*.{ext}" for ext in DEFAULT_OUTPUT_EXTENSIONS],
    "/content/outputs/**/*",
    "/content/results/**/*",
    "/content/checkpoints/**/*",
]

DEFAULT_DRIVE_FOLDER = "ColabTracker_Results"


def find_result_files(patterns: Optional[list[str]] = None) -> list[str]:
    """Find output files matching the given glob patterns."""
    patterns = patterns or DEFAULT_OUTPUT_PATTERNS
    files: set = set()
    for pattern in patterns:
        for path in _glob.glob(pattern, recursive=True):
            if os.path.isfile(path):
                files.add(path)
    return sorted(files, key=lambda f: os.path.getmtime(f), reverse=True)


def _ensure_drive_mounted() -> bool:
    """Mount Google Drive if not already mounted. Returns True if mounted."""
    drive_root = "/content/drive"
    if os.path.ismount(drive_root) or os.path.exists(os.path.join(drive_root, "MyDrive")):
        return True
    try:
        from google.colab import drive  # type: ignore[import]

        drive.mount(drive_root)
        return True
    except Exception as e:
        logger.warning(f"[ColabTracker] Could not mount Google Drive: {e}")
        return False


def save_results_to_drive(
    notifier: Any,
    drive_folder: str = DEFAULT_DRIVE_FOLDER,
    file_paths: Optional[list[str]] = None,
) -> bool:
    """
    Zip result files and save to Google Drive.

    Called ONLY when the user explicitly requests it via /save or inline button.
    Never called automatically — the user is always in control.

    Args:
        notifier: TelegramNotifier instance for status messages
        drive_folder: folder name inside MyDrive
        file_paths: specific files to save, or None to auto-detect

    Returns:
        True if save was successful
    """
    # Find files
    if file_paths is None:
        file_paths = find_result_files()

    if not file_paths:
        ext_list = ", ".join(f".{e}" for e in DEFAULT_OUTPUT_EXTENSIONS)
        notifier.send_message(
            "📦 <b>No output files found.</b>\n\n"
            f"Looked for: {ext_list}\n"
            "and files in /content/outputs/, /content/results/, /content/checkpoints/"
        )
        return False

    notifier.send_message(f"💾 Saving {len(file_paths)} files to Google Drive...")

    if not _ensure_drive_mounted():
        notifier.send_message(
            "❌ <b>Could not mount Google Drive.</b>\n"
            "Make sure Drive is accessible. Try running this in a cell:\n"
            "<code>from google.colab import drive; drive.mount('/content/drive')</code>"
        )
        return False

    # Create target directory
    drive_path = f"/content/drive/MyDrive/{drive_folder}"
    try:
        os.makedirs(drive_path, exist_ok=True)
    except Exception as e:
        notifier.send_message(f"❌ Could not create Drive folder: {e}")
        return False

    # Create zip
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_filename = f"results_{timestamp}.zip"
    zip_filepath = os.path.join(drive_path, zip_filename)

    try:
        total_size = 0
        file_names: list[str] = []

        with zipfile.ZipFile(zip_filepath, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in file_paths:
                arcname = os.path.basename(path)
                # Avoid duplicate names in zip
                counter = 1
                original = arcname
                existing = [info.filename for info in zf.filelist]
                while arcname in existing:
                    name, ext = os.path.splitext(original)
                    arcname = f"{name}_{counter}{ext}"
                    counter += 1
                zf.write(path, arcname)
                total_size += os.path.getsize(path)
                file_names.append(arcname)

        # Format size
        if total_size > 1024 * 1024 * 1024:
            size_str = f"{total_size / (1024**3):.1f} GB"
        elif total_size > 1024 * 1024:
            size_str = f"{total_size / (1024**2):.1f} MB"
        else:
            size_str = f"{total_size / 1024:.0f} KB"

        file_list = "\n".join(f"  • {name}" for name in file_names[:10])
        if len(file_names) > 10:
            file_list += f"\n  ... and {len(file_names) - 10} more"

        notifier.send_message(
            f"✅ <b>Results saved to Google Drive</b>\n\n"
            f"📁 <code>MyDrive/{drive_folder}/{zip_filename}</code>\n"
            f"📊 {len(file_names)} files — {size_str}\n\n"
            f"{file_list}\n\n"
            f"Access from your phone (Google Drive app) or laptop."
        )
        return True

    except Exception as e:
        logger.warning(f"[ColabTracker] Drive save failed: {e}")
        # Clean up partial zip
        try:
            if os.path.exists(zip_filepath):
                os.remove(zip_filepath)
        except Exception as cleanup_err:
            logger.debug(
                "[ColabTracker] Could not clean up partial zip %s: %s",
                zip_filepath,
                cleanup_err,
            )
        notifier.send_message(f"❌ Could not save results: {e}")
        return False
