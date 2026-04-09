import logging
import sys
import threading
from typing import Any, Optional

logger = logging.getLogger("colab_tracker")

# Tracks all active patches so remove_hooks() can cleanly restore them.
# Values are either:
#   - original callable (for setattr restoration)
#   - StdoutMetricParser instance (call .stop() to restore)
_patches_applied: dict[str, Any] = {}

# Serializes install/remove to make them idempotent under concurrent callers.
# install_hooks() is called both eagerly (from activate()) and lazily at every
# pre_run_cell boundary on the main thread, AND from Telegram handler callbacks
# on the bot thread. Without this lock, two threads seeing _patches_applied
# empty will both install, losing the saved original callable and breaking
# remove_hooks(). RLock so the per-framework installers can re-enter safely.
_patches_lock = threading.RLock()


def detect_framework() -> Optional[str]:
    """
    Detect which ML framework is in use by checking sys.modules.

    Returns: 'keras', 'huggingface', 'lightning', 'pytorch', or None.

    Priority matters: HuggingFace imports torch, so HF is checked first.
    Lightning also uses torch, so it's checked before plain pytorch.
    """
    if "transformers" in sys.modules:
        try:
            from transformers import Trainer  # type: ignore[import]  # noqa: F401

            return "huggingface"
        except ImportError:
            pass

    if "lightning" in sys.modules or "pytorch_lightning" in sys.modules:
        return "lightning"

    if "tensorflow" in sys.modules or "keras" in sys.modules:
        return "keras"

    if "torch" in sys.modules:
        return "pytorch"

    return None


def install_hooks(tracker: Any, framework: Optional[str] = None) -> Optional[str]:
    """
    Install framework-specific training hooks.
    Auto-detects the framework if not specified.

    Returns the framework name that was hooked, or None.
    """
    if framework is None:
        framework = detect_framework()

    if framework is None:
        # Silent by design: install_hooks() is called on every pre_run_cell,
        # so a per-call debug log would flood the notebook (hundreds of lines
        # with debug=True). Observability for "no framework at start()" is
        # covered by the activate() stdout print.
        return None

    # Serialize install to avoid double-patching (see _patches_lock comment).
    with _patches_lock:
        try:
            if framework == "keras":
                from colab_tracker.frameworks.keras_hook import install_keras_hook

                install_keras_hook(tracker)
            elif framework == "huggingface":
                from colab_tracker.frameworks.hf_hook import install_hf_hook

                install_hf_hook(tracker)
            elif framework == "lightning":
                from colab_tracker.frameworks.lightning_hook import install_lightning_hook

                install_lightning_hook(tracker)
            elif framework == "pytorch":
                from colab_tracker.frameworks.pytorch_hook import install_pytorch_hook

                install_pytorch_hook(tracker)
            else:
                logger.warning(f"[ColabTracker] Unknown framework: {framework}")
                return None

            logger.debug(f"[ColabTracker] Hooked into {framework}")
            return framework

        except Exception as e:
            logger.warning(f"[ColabTracker] Failed to hook {framework}: {e}")
            return None


def _restore(name: str, value: Any) -> None:
    """
    Restore ``<module>.<...>.<attr>`` (possibly traversing classes) to ``value``.

    The stored key encodes an attribute path that may cross module/class
    boundaries — e.g. ``keras.Model.fit`` where ``keras`` is a module and
    ``Model`` is a class defined inside it. Naively splitting on the last dot
    and calling ``importlib.import_module("keras.Model")`` raises
    ``ModuleNotFoundError`` because ``keras.Model`` is not a module.

    Instead, walk module prefixes from longest to shortest, pick the longest
    one that imports cleanly, and use ``getattr`` to traverse the remaining
    attribute chain before the final ``setattr``.
    """
    import importlib

    parts = name.split(".")
    for i in range(len(parts) - 1, 0, -1):
        module_path = ".".join(parts[:i])
        attr_chain = parts[i:]
        try:
            mod = importlib.import_module(module_path)
        except ImportError:
            continue
        obj: Any = mod
        for a in attr_chain[:-1]:
            obj = getattr(obj, a)
        setattr(obj, attr_chain[-1], value)
        logger.debug(f"[ColabTracker] Restored {name}")
        return
    logger.warning(
        f"[ColabTracker] Could not find importable prefix for {name}; "
        f"patch not restored (class may be gone after runtime reset)"
    )


def remove_hooks() -> None:
    """Restore all monkey-patched functions and stop any active parsers."""
    with _patches_lock:
        # Snapshot under lock so a concurrent install_hooks() can't mutate
        # the dict mid-iteration (would raise RuntimeError).
        snapshot = list(_patches_applied.items())
        for name, value in snapshot:
            try:
                # StdoutMetricParser stores .stop() — call it to restore sys.stdout
                if hasattr(value, "stop") and callable(value.stop):
                    value.stop()
                    logger.debug(f"[ColabTracker] Stopped {name}")
                else:
                    _restore(name, value)
            except Exception as e:
                logger.warning(f"[ColabTracker] Failed to restore {name}: {e}")

        _patches_applied.clear()
