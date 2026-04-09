"""
tests/e2e/phase2_runbook.py — ordered step list for the Phase 2 e2e test.

Each Step is a pure data record. The driver (tests/e2e/driver.py) walks
STEPS in order, dispatching browser steps as Playwright MCP instructions
(for Claude to execute) and telegram steps as subprocess calls to
tools/telethon_verify.py.

Step kinds:
    browser.run_cell(index, timeout_s)
    browser.wait_cell_done(index, timeout_s)
    browser.assert_cell_output_contains(index, substring)
    browser.dismiss_modals()            — pre-hook for stray dialogs
    tg.wait_for_message(pattern, timeout_s, *, regex, capture_as)
    tg.wait_for_photo(caption, timeout_s, *, capture_as)
    tg.send_command(text)
    tg.click_button(capture_ref, label)
    tg.assert_has_buttons(capture_ref, labels)
    tg.assert_no_messages(window_s)
    sleep(seconds)

`capture_as` stores the matched MessageRecord under a name the driver can
look up later (e.g. for click_button / assert_has_buttons referencing the
same message). `capture_ref` is the name to retrieve.

Feature IDs tag each step with the Phase 2 feature it verifies so the
post-run report can render a feature matrix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# --- Feature IDs (must match keys in the report feature matrix) ------------

FEATURE_STARTUP_NOTIFICATION = "startup_notification"
FEATURE_FRAMEWORK_AUTO_DETECT = "framework_auto_detect"
FEATURE_TRAINING_DETECTED = "training_detected"
FEATURE_PERIODIC_UPDATES = "periodic_updates"
FEATURE_TRAINING_COMPLETE = "training_complete"
FEATURE_METRICS_COMMAND = "metrics_command"
FEATURE_CHART_COMMAND = "chart_command"
FEATURE_MANUAL_LOG_API = "manual_log_api"
FEATURE_ANOMALY_NAN = "anomaly_nan"
FEATURE_ANOMALY_CONTINUE = "anomaly_continue_button"
FEATURE_REMOTE_STOP = "remote_stop"
FEATURE_SAVE_TO_DRIVE = "save_to_drive"
FEATURE_DONE_COMPLETION = "done_completion_message"
FEATURE_STOP_CLEANUP = "stop_cleanup_no_leak"
FEATURE_CHART_BUTTON = "chart_button_followup"

ALL_FEATURES = [
    FEATURE_STARTUP_NOTIFICATION,
    FEATURE_FRAMEWORK_AUTO_DETECT,
    FEATURE_TRAINING_DETECTED,
    FEATURE_PERIODIC_UPDATES,
    FEATURE_TRAINING_COMPLETE,
    FEATURE_METRICS_COMMAND,
    FEATURE_CHART_COMMAND,
    FEATURE_MANUAL_LOG_API,
    FEATURE_ANOMALY_NAN,
    FEATURE_ANOMALY_CONTINUE,
    FEATURE_REMOTE_STOP,
    FEATURE_SAVE_TO_DRIVE,
    FEATURE_DONE_COMPLETION,
    FEATURE_STOP_CLEANUP,
    FEATURE_CHART_BUTTON,
]


# --- Step schema ------------------------------------------------------------


@dataclass
class Step:
    kind: str
    args: dict[str, Any] = field(default_factory=dict)
    # Short human-readable label shown in driver logs.
    label: str = ""
    # Feature IDs this step contributes to (may be empty for plumbing steps).
    features: list[str] = field(default_factory=list)
    # If set, store the matched MessageRecord under this name.
    capture_as: str | None = None


def browser_run_cell(index: int, timeout_s: float, label: str, features: list[str] | None = None) -> Step:
    return Step(
        kind="browser.run_cell",
        args={"index": index, "timeout_s": timeout_s},
        label=label,
        features=features or [],
    )


def browser_wait_cell_done(index: int, timeout_s: float, label: str = "") -> Step:
    return Step(
        kind="browser.wait_cell_done",
        args={"index": index, "timeout_s": timeout_s},
        label=label or f"wait cell {index} done",
    )


def browser_assert_output_contains(index: int, substring: str, label: str = "", features: list[str] | None = None) -> Step:
    return Step(
        kind="browser.assert_cell_output_contains",
        args={"index": index, "substring": substring},
        label=label or f"cell {index} output contains {substring!r}",
        features=features or [],
    )


def browser_dismiss_modals() -> Step:
    return Step(kind="browser.dismiss_modals", label="dismiss stray modals")


def tg_wait_for_message(
    pattern: str,
    timeout_s: float,
    *,
    regex: bool = False,
    capture_as: str | None = None,
    label: str = "",
    features: list[str] | None = None,
) -> Step:
    return Step(
        kind="tg.wait_for_message",
        args={"pattern": pattern, "timeout_s": timeout_s, "regex": regex},
        label=label or f"wait bot msg {pattern!r}",
        features=features or [],
        capture_as=capture_as,
    )


def tg_wait_for_photo(
    caption: str | None,
    timeout_s: float,
    *,
    capture_as: str | None = None,
    label: str = "",
    features: list[str] | None = None,
) -> Step:
    return Step(
        kind="tg.wait_for_photo",
        args={"caption": caption, "timeout_s": timeout_s},
        label=label or "wait bot photo",
        features=features or [],
        capture_as=capture_as,
    )


def tg_send_command(text: str, label: str = "") -> Step:
    return Step(
        kind="tg.send_command",
        args={"text": text},
        label=label or f"send {text!r}",
    )


def tg_click_button(capture_ref: str, button_label: str, label: str = "", features: list[str] | None = None) -> Step:
    return Step(
        kind="tg.click_button",
        args={"capture_ref": capture_ref, "label": button_label},
        label=label or f"click {button_label!r} on {capture_ref}",
        features=features or [],
    )


def tg_assert_has_buttons(capture_ref: str, labels: list[str], label: str = "", features: list[str] | None = None) -> Step:
    return Step(
        kind="tg.assert_has_buttons",
        args={"capture_ref": capture_ref, "labels": labels},
        label=label or f"assert buttons {labels} on {capture_ref}",
        features=features or [],
    )


def tg_assert_no_messages(window_s: float, label: str = "", features: list[str] | None = None) -> Step:
    return Step(
        kind="tg.assert_no_messages",
        args={"window_s": window_s},
        label=label or f"no bot msgs for {window_s}s",
        features=features or [],
    )


def sleep(seconds: float) -> Step:
    return Step(kind="sleep", args={"seconds": seconds}, label=f"sleep {seconds}s")


# --- The runbook ------------------------------------------------------------
#
# Cell indices are 0-based into phase2_e2e.ipynb:
#   0  = !pip install (run manually by operator during bootstrap)
#   1  = colab_tracker.start(...)
#   2  = imports (tf, numpy)
#   3  = keras model.fit
#   4  = tracker.get_latest / /metrics probe
#   5  = generate_training_chart / /chart probe
#   6  = manual log() loop
#   7  = NaN injection
#   8  = should_stop loop + /stop
#   9  = dummy file + /save
#   10 = colab_tracker.done()
#   11 = colab_tracker.stop()

STEPS: list[Step] = [
    # ---- Cell 1: colab_tracker.start() ----
    browser_run_cell(1, 30, "run cell 1 (start)"),
    browser_wait_cell_done(1, 30),
    tg_wait_for_message(
        r"🟢.*(Monitoring active|ColabTracker active)",
        15,
        regex=True,
        capture_as="startup_msg",
        label="wait startup notification",
        features=[FEATURE_STARTUP_NOTIFICATION],
    ),

    # ---- Cell 2: imports ----
    browser_run_cell(2, 60, "run cell 2 (imports)"),
    browser_wait_cell_done(2, 60),

    # ---- Cell 3: keras model.fit ----
    browser_run_cell(3, 180, "run cell 3 (model.fit)",
                     features=[FEATURE_FRAMEWORK_AUTO_DETECT]),
    tg_wait_for_message(
        "Training detected",
        20,
        capture_as="training_detected_msg",
        label="wait 'Training detected'",
        features=[FEATURE_TRAINING_DETECTED],
    ),
    # Expect ≥3 periodic progress updates. The runbook encodes this as
    # three sequential waits, each lenient enough to survive CPU backend.
    tg_wait_for_message(
        "Training progress",
        60,
        capture_as="progress_1",
        label="wait progress update 1",
        features=[FEATURE_PERIODIC_UPDATES],
    ),
    tg_wait_for_message(
        "Training progress",
        60,
        capture_as="progress_2",
        label="wait progress update 2",
        features=[FEATURE_PERIODIC_UPDATES],
    ),
    tg_wait_for_message(
        "Training progress",
        60,
        capture_as="progress_3",
        label="wait progress update 3",
        features=[FEATURE_PERIODIC_UPDATES],
    ),
    browser_wait_cell_done(3, 180),
    tg_wait_for_message(
        "Training complete",
        30,
        capture_as="training_complete_msg",
        label="wait 'Training complete'",
        features=[FEATURE_TRAINING_COMPLETE],
    ),
    tg_assert_has_buttons(
        "training_complete_msg",
        ["Chart", "Save", "Disconnect"],
        features=[FEATURE_TRAINING_COMPLETE],
    ),

    # ---- Cell 4: tracker.get_latest() + /metrics ----
    browser_run_cell(4, 20, "run cell 4 (get_latest)"),
    browser_wait_cell_done(4, 20),
    tg_send_command("/metrics"),
    tg_wait_for_message(
        r"epoch.*loss",
        15,
        regex=True,
        capture_as="metrics_reply",
        label="wait /metrics reply",
        features=[FEATURE_METRICS_COMMAND],
    ),

    # ---- Cell 5: chart + /chart ----
    browser_run_cell(5, 20, "run cell 5 (generate chart)"),
    browser_wait_cell_done(5, 20),
    tg_send_command("/chart"),
    tg_wait_for_photo(
        None,
        20,
        capture_as="chart_photo",
        label="wait /chart photo",
        features=[FEATURE_CHART_COMMAND],
    ),

    # ---- Cell 6: manual log() loop ----
    browser_run_cell(6, 30, "run cell 6 (manual log loop)",
                     features=[FEATURE_MANUAL_LOG_API]),
    tg_wait_for_message(
        "Training progress",
        30,
        capture_as="manual_progress",
        label="wait manual-loop progress",
        features=[FEATURE_MANUAL_LOG_API, FEATURE_PERIODIC_UPDATES],
    ),
    browser_wait_cell_done(6, 30),
    tg_wait_for_message(
        "Training complete",
        15,
        capture_as="manual_complete",
        label="wait manual-loop complete",
        features=[FEATURE_MANUAL_LOG_API],
    ),

    # ---- Cell 7: NaN injection ----
    browser_run_cell(7, 15, "run cell 7 (NaN anomaly)"),
    browser_wait_cell_done(7, 15),
    tg_wait_for_message(
        "🔴",
        10,
        capture_as="anomaly_msg",
        label="wait NaN anomaly CRITICAL",
        features=[FEATURE_ANOMALY_NAN],
    ),
    tg_assert_has_buttons(
        "anomaly_msg",
        ["Stop", "Continue", "Ask AI"],
        features=[FEATURE_ANOMALY_NAN],
    ),
    tg_click_button(
        "anomaly_msg",
        "Continue",
        label="click Continue on anomaly",
        features=[FEATURE_ANOMALY_CONTINUE],
    ),
    tg_wait_for_message(
        "Training continues",
        10,
        label="wait anomaly-continue ack",
        features=[FEATURE_ANOMALY_CONTINUE],
    ),

    # ---- Cell 8: should_stop loop + /stop ----
    browser_run_cell(8, 30, "start cell 8 (should_stop loop)"),
    sleep(2.0),  # give the loop time to enter the polling phase
    tg_send_command("/stop"),
    tg_wait_for_message(
        r"Interrupt|Stop",
        10,
        regex=True,
        label="wait /stop ack",
        features=[FEATURE_REMOTE_STOP],
    ),
    browser_wait_cell_done(8, 30),
    browser_assert_output_contains(
        8,
        "Stop",
        label="cell 8 printed stop confirmation",
        features=[FEATURE_REMOTE_STOP],
    ),

    # ---- Cell 9: dummy file + /save ----
    browser_run_cell(9, 20, "run cell 9 (dummy file)"),
    browser_wait_cell_done(9, 20),
    tg_send_command("/save"),
    tg_wait_for_message(
        "Finding",
        10,
        label="wait /save 'finding' ack",
        features=[FEATURE_SAVE_TO_DRIVE],
    ),
    tg_wait_for_message(
        "saved",
        90,  # generous: Drive mount can be slow on first use
        label="wait /save completion (Drive)",
        features=[FEATURE_SAVE_TO_DRIVE],
    ),

    # ---- Cell 10: done() ----
    browser_run_cell(10, 15, "run cell 10 (done)"),
    browser_wait_cell_done(10, 15),
    tg_wait_for_message(
        "Notebook finished",
        15,
        capture_as="done_msg",
        label="wait 'Notebook finished'",
        features=[FEATURE_DONE_COMPLETION],
    ),
    tg_assert_has_buttons(
        "done_msg",
        ["Chart", "Save", "Disconnect", "Keep alive", "Summary"],
        features=[FEATURE_DONE_COMPLETION],
    ),
    # Bonus: click the Chart button and verify a photo follows.
    tg_click_button(
        "done_msg",
        "Chart",
        label="click Chart on done msg",
        features=[FEATURE_CHART_BUTTON],
    ),
    tg_wait_for_photo(
        None,
        20,
        label="wait chart photo after button click",
        features=[FEATURE_CHART_BUTTON],
    ),

    # ---- Cell 11: stop() cleanup ----
    browser_run_cell(11, 10, "run cell 11 (stop)"),
    browser_wait_cell_done(11, 10),
    tg_assert_no_messages(
        5.0,
        label="no messages after stop()",
        features=[FEATURE_STOP_CLEANUP],
    ),
]
