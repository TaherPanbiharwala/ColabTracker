"""
tests/e2e/colab_selectors.py — pinned Colab DOM selectors + action recipes.

Colab has no stable data-testid attributes. Every selector below is brittle
by definition; when Colab ships a UI change the runbook will break at
wait_cell_done / run_cell and the fix is a single-file update here.

Last verified: 2026-04-09 (initial pin — must be re-verified via Playwright
MCP page snapshot on the first real run).

The driver imports this module and passes the resulting objects to Claude
so Claude can translate them into Playwright MCP calls. These are *instructions*
(what to click, what to wait for, how to detect failure), not executable Python —
Playwright MCP tool calls are issued by Claude, not by this module.
"""

from __future__ import annotations

from dataclasses import dataclass


# --- Cell container ---------------------------------------------------------

# Every Colab code cell is `div.cell.code` with an ordinal position in the
# notebook. The runbook indexes cells 0-based.
CELL_CONTAINER = "div.cell.code"


def cell_locator(index: int) -> str:
    """CSS selector fragment — caller composes it into the Playwright locator
    semantics (e.g. `page.locator(CELL_CONTAINER).nth(index)`). Returned as a
    human-readable description Claude can translate to MCP calls."""
    return f"{CELL_CONTAINER} [nth={index}]"


# --- Run a cell -------------------------------------------------------------

# Preferred: click the cell body (NOT inside the Monaco editor, which eats
# keystrokes) to focus it, then press Cmd/Ctrl+Enter to run.
# Fallback (if keyboard doesn't dispatch): hover the cell to reveal the play
# button and click `button[aria-label="Run cell"]` inside the cell.
RUN_CELL_KEYBOARD_MAC = "Meta+Enter"
RUN_CELL_KEYBOARD_LINUX = "Control+Enter"
RUN_CELL_BUTTON = 'button[aria-label="Run cell"]'

# Safe place to click to focus the cell without entering the editor: the
# execution-count gutter on the left edge of the cell.
CELL_FOCUS_GUTTER = ".cell.code .execution-count"


# --- Wait for cell to finish ------------------------------------------------

# While running, Colab adds `.running` (and briefly `.queued`) to descendants
# of the cell. Cell is done when neither is present AND .execution-count has
# non-empty text (a number in square brackets).
CELL_RUNNING_MARKERS = ".running, .queued"
CELL_EXECUTION_COUNT = ".execution-count"


# --- Error output -----------------------------------------------------------

# Colab renders Python tracebacks inside `.output_error` (classic) or
# `.output-error` (newer). Fall back to text-match on `Traceback (most recent`.
CELL_ERROR_MARKERS = ".output_error, .output-error"
CELL_ERROR_TEXT_PROBE = "Traceback (most recent call last):"


# --- Cell output scraping ---------------------------------------------------

# For assert_cell_output_contains: walk `.output_area` descendants and join
# their text content. Colab sometimes lazy-renders long outputs, so the
# driver scrolls the cell into view before scraping.
CELL_OUTPUT_AREA = ".output_area, .output-area"


# --- Notebook-level controls ------------------------------------------------

# Trust / "Run anyway" warning modal (appears the first time a notebook
# authored outside Google is opened).
RUN_ANYWAY_BUTTON = 'button:has-text("Run anyway")'

# Runtime reconnect — appears if the Colab runtime drops mid-test.
RECONNECT_BUTTON = 'button:has-text("Reconnect")'

# Drive OAuth — appears on first /save if Drive wasn't previously authorized
# in the current Chrome profile. The driver treats this as a manual-intervention
# pause point, NOT an automated click.
DRIVE_OAUTH_IFRAME_HOST = "accounts.google.com"

# Generic modal dismissal used as a pre-hook before every run_cell step, in
# case a dialog pops up between cells.
MODAL_DIALOG = 'div[role="dialog"]'


# --- Actions (instruction records) ------------------------------------------


@dataclass(frozen=True)
class CellAction:
    """Semantic description of an action on a specific cell.

    Fields are for Claude to translate into Playwright MCP calls; this module
    does not execute them. Kind is one of:
      - focus            : scroll into view + click the focus gutter
      - run              : focus, then keyboard Cmd/Ctrl+Enter
      - wait_done        : poll until running markers clear
      - scrape_output    : return the text content of the output area
      - check_error      : True if error markers are present
    """

    kind: str
    cell_index: int
    timeout_s: float | None = None


def focus(index: int) -> CellAction:
    return CellAction("focus", index)


def run(index: int) -> CellAction:
    return CellAction("run", index)


def wait_done(index: int, timeout_s: float) -> CellAction:
    return CellAction("wait_done", index, timeout_s)


def scrape_output(index: int) -> CellAction:
    return CellAction("scrape_output", index)


def check_error(index: int) -> CellAction:
    return CellAction("check_error", index)


# --- Selector contract ------------------------------------------------------

SELECTORS = {
    "cell_container": CELL_CONTAINER,
    "cell_focus_gutter": CELL_FOCUS_GUTTER,
    "running_markers": CELL_RUNNING_MARKERS,
    "execution_count": CELL_EXECUTION_COUNT,
    "error_markers": CELL_ERROR_MARKERS,
    "error_text_probe": CELL_ERROR_TEXT_PROBE,
    "output_area": CELL_OUTPUT_AREA,
    "run_anyway_button": RUN_ANYWAY_BUTTON,
    "reconnect_button": RECONNECT_BUTTON,
    "modal_dialog": MODAL_DIALOG,
    "run_cell_keyboard_mac": RUN_CELL_KEYBOARD_MAC,
    "run_cell_keyboard_linux": RUN_CELL_KEYBOARD_LINUX,
    "run_cell_button_fallback": RUN_CELL_BUTTON,
    "drive_oauth_iframe_host": DRIVE_OAUTH_IFRAME_HOST,
}
