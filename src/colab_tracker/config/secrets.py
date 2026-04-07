import logging
import os
from typing import Optional

logger = logging.getLogger("colab_tracker")


def get_secret(key: str) -> Optional[str]:
    """
    Read a secret value. Priority:
    1. Google Colab Secrets (userdata)
    2. Environment variable
    3. None
    """
    try:
        from google.colab import userdata  # type: ignore[import]

        value = userdata.get(key)
        if value:
            return value
    except (ImportError, ModuleNotFoundError):
        pass
    except Exception as e:
        logger.debug(f"[ColabTracker] Colab secret '{key}' not found: {e}")

    return os.environ.get(key)


def require_secret(key: str) -> str:
    """Read a secret, raise clear error if missing."""
    value = get_secret(key)
    if not value:
        raise ValueError(
            f"[ColabTracker] Required secret '{key}' not found.\n"
            "Add it to Colab Secrets (key icon in left sidebar) "
            "or set it as an environment variable.\n"
            "See: https://github.com/TaherPanbiharwala/colab-tracker#setup"
        )
    return value
