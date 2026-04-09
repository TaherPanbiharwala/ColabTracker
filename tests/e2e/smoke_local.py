#!/usr/bin/env python3
"""
Layer 2 smoke test — runs the entire ColabTracker public API end-to-end
with all four external boundaries mocked. Must complete in <10 seconds and
exit non-zero on any failure.

This is the "did I break the import chain or the dataclass shapes" gate.
It is intentionally a single script (not pytest) so a developer can run

    python tests/e2e/smoke_local.py

without any test infrastructure and get an immediate go/no-go signal.
"""

from __future__ import annotations

import logging
import sys
import traceback
from unittest.mock import MagicMock, patch

# Silence matplotlib's font-discovery DEBUG spam — colab_tracker.start(debug=True)
# calls logging.basicConfig(level=DEBUG) which otherwise floods stdout.
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)


def _fake_nvidia_smi(*_args, **_kwargs):
    result = MagicMock()
    result.returncode = 0
    result.stdout = "Tesla T4, 2048, 15360, 45"
    return result


def _fake_get_secret(key: str):
    return {
        "TELEGRAM_BOT_TOKEN": "smoke_test_token",
        "TELEGRAM_CHAT_ID": "smoke_test_chat",
    }.get(key)


def _fake_ipython():
    ip = MagicMock()
    ip.events = MagicMock()
    ip.events.register = MagicMock()
    ip.events.unregister = MagicMock()
    ip.set_custom_exc = MagicMock()
    return ip


def main() -> int:
    # Patch every external boundary before importing colab_tracker so that
    # any import-time side effect is caught by the mocks.
    fake_ip = _fake_ipython()
    httpx_instance = MagicMock()
    httpx_instance.post.return_value = MagicMock(status_code=200, text="ok")

    patches = [
        patch("colab_tracker.config.secrets.get_secret", side_effect=_fake_get_secret),
        patch("colab_tracker.core.monitor.get_ipython", return_value=fake_ip),
        patch("colab_tracker.notifications.notify.httpx.Client", return_value=httpx_instance),
        patch("colab_tracker.core.gpu.subprocess.run", side_effect=_fake_nvidia_smi),
        patch("colab_tracker.core.monitor.TelegramBot.start"),
        patch("colab_tracker.core.monitor.TelegramBot.stop"),
    ]
    for p in patches:
        p.start()

    try:
        import colab_tracker
        from colab_tracker import frameworks as fw
        from colab_tracker.core.tracker import TrainingMetrics
        from colab_tracker.notifications.charts import generate_training_chart

        # 1. start() with non-default Phase 2 settings to catch the
        # "extra='ignore' silently drops fields" regression.
        colab_tracker.start(
            debug=True,
            auto_disconnect=False,
            metrics_interval=2,
            anomaly_detection=True,
        )
        assert colab_tracker._tracker_instance is not None, "start() did not create instance"
        s = colab_tracker._tracker_instance.settings
        assert s.metrics_interval == 2, f"metrics_interval not forwarded: {s.metrics_interval}"
        assert s.anomaly_detection is True, "anomaly_detection not forwarded"

        # 2. log() ten times — verify history grows.
        for i in range(1, 11):
            colab_tracker.log(epoch=i, loss=1.0 / i, accuracy=0.5 + i * 0.04)
        history = colab_tracker._tracker_instance.training_tracker.get_history()
        assert len(history) == 10, f"expected 10 history entries, got {len(history)}"

        # 3. NaN injection — verify the anomaly detector classifies it CRITICAL.
        tracker = colab_tracker._tracker_instance.training_tracker
        tracker.anomaly_detector._last_alert_epoch = None  # bypass dedup
        nan_metric = TrainingMetrics(epoch=999, loss=float("nan"))
        tracker.report(nan_metric)
        # The detector should have fired; check by re-running detect manually.
        from colab_tracker.core.anomaly import Severity

        anomaly = tracker.anomaly_detector.check(tracker.metrics_history[-2:])
        # detector dedups by epoch, so checking on a fresh slice is more reliable
        # than asserting on the just-fired one
        if anomaly is None:
            tracker.anomaly_detector._last_alert_epoch = None
            anomaly = tracker.anomaly_detector.check([
                TrainingMetrics(epoch=1, loss=0.1),
                TrainingMetrics(epoch=2, loss=float("nan")),
            ])
        assert anomaly is not None, "NaN did not produce an anomaly"
        assert anomaly.severity == Severity.CRITICAL, (
            f"NaN should be CRITICAL, got {anomaly.severity}"
        )

        # 4. Chart generation — should produce a valid PNG.
        png = generate_training_chart(history)
        assert png is not None, "chart returned None"
        assert len(png) > 1024, f"chart suspiciously small: {len(png)} bytes"
        assert png[:8] == b"\x89PNG\r\n\x1a\n", "chart bytes are not a PNG"

        # 5. should_stop() — false initially, true after flag is set.
        assert colab_tracker.should_stop() is False, "should_stop() lied about initial state"
        colab_tracker._tracker_instance.state.stop_requested = True
        assert colab_tracker.should_stop() is True, "should_stop() did not see flag flip"
        colab_tracker._tracker_instance.state.stop_requested = False

        # 6. done() — must not raise.
        colab_tracker.done()

        # 7. stop() — must clean up _patches_applied and singleton.
        colab_tracker.stop()
        assert colab_tracker._tracker_instance is None, "stop() did not clear singleton"
        assert fw._patches_applied == {}, (
            f"_patches_applied not cleared: {list(fw._patches_applied)}"
        )

        print("SMOKE OK")
        return 0

    except Exception:
        traceback.print_exc()
        print("SMOKE FAIL", file=sys.stderr)
        return 1
    finally:
        import contextlib

        for p in patches:
            with contextlib.suppress(RuntimeError):
                p.stop()


if __name__ == "__main__":
    sys.exit(main())
