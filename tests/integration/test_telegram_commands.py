"""
Telegram command handler integration: drives every /command directly with
mocked Update / Context. Verifies the wiring from handler → state →
notifier (FakeTelegram) is intact for the full live monitor.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from colab_tracker.core.tracker import TrainingMetrics


@pytest.mark.asyncio
class TestCmdStatus:
    async def test_replies_with_status(self, monitor, make_update):
        update = make_update()
        await monitor.bot.handlers.cmd_status(update, MagicMock())
        update.message.reply_text.assert_called_once()
        text = update.message.reply_text.call_args[0][0]
        # status text contains cell counters and elapsed
        assert "0" in text  # cells_completed=0


@pytest.mark.asyncio
class TestCmdMetrics:
    async def test_no_metrics_yet(self, monitor, make_update):
        update = make_update()
        await monitor.bot.handlers.cmd_metrics(update, MagicMock())
        text = update.message.reply_text.call_args[0][0]
        assert "No training metrics" in text

    async def test_returns_latest_after_report(self, monitor, make_update):
        monitor.training_tracker.report(
            TrainingMetrics(epoch=5, loss=0.123, accuracy=0.85)
        )
        update = make_update()
        await monitor.bot.handlers.cmd_metrics(update, MagicMock())
        text = update.message.reply_text.call_args[0][0]
        assert "5" in text  # epoch number appears


@pytest.mark.asyncio
class TestCmdChart:
    async def test_not_enough_data(self, monitor, make_update):
        update = make_update()
        await monitor.bot.handlers.cmd_chart(update, MagicMock())
        text = update.message.reply_text.call_args[0][0]
        assert "Not enough" in text or "2+" in text

    async def test_sends_photo_with_data(
        self, monitor, fake_telegram, make_update
    ):
        for i in range(1, 6):
            monitor.training_tracker.report(
                TrainingMetrics(epoch=i, loss=1.0 / i)
            )
        fake_telegram.photos.clear()
        update = make_update()
        await monitor.bot.handlers.cmd_chart(update, MagicMock())
        assert len(fake_telegram.photos) == 1
        assert fake_telegram.photos[0]["bytes"][:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.asyncio
class TestCmdSave:
    async def test_calls_save_results_to_drive(self, monitor, make_update):
        update = make_update()
        with patch(
            "colab_tracker.core.downloader.save_results_to_drive"
        ) as mock_save:
            await monitor.bot.handlers.cmd_save(update, MagicMock())
            mock_save.assert_called_once()
            # Should pass the configured drive folder
            call_kwargs = mock_save.call_args.kwargs
            assert call_kwargs.get("drive_folder") == monitor.settings.drive_folder


@pytest.mark.asyncio
class TestCmdStop:
    async def test_no_executing_cell_replies(self, monitor, make_update):
        monitor.state.is_executing = False
        update = make_update()
        await monitor.bot.handlers.cmd_stop(update, MagicMock())
        text = update.message.reply_text.call_args[0][0]
        assert "No cell" in text

    async def test_sets_stop_requested_when_executing(
        self, monitor, make_update
    ):
        monitor.state.is_executing = True
        update = make_update()
        with patch("colab_tracker.notifications.handlers._thread.interrupt_main"):
            await monitor.bot.handlers.cmd_stop(update, MagicMock())
        assert monitor.state.stop_requested is True


@pytest.mark.asyncio
class TestCmdKill:
    async def test_calls_disconnect_gpu(self, monitor, make_update):
        update = make_update()
        with patch(
            "colab_tracker.notifications.handlers.disconnect_gpu"
        ) as mock_disc:
            await monitor.bot.handlers.cmd_kill(update, MagicMock())
            mock_disc.assert_called_once()


@pytest.mark.asyncio
class TestCallbackChart:
    async def test_chart_callback_sends_photo(
        self, monitor, fake_telegram, make_update
    ):
        for i in range(1, 6):
            monitor.training_tracker.report(
                TrainingMetrics(epoch=i, loss=1.0 / i)
            )
        fake_telegram.photos.clear()
        update = make_update(data="chart")
        await monitor.bot.handlers.handle_callback(update, MagicMock())
        assert len(fake_telegram.photos) == 1


@pytest.mark.asyncio
class TestCallbackStopTraining:
    async def test_stop_training_calls_interruptor(self, monitor, make_update):
        update = make_update(data="stop_training")
        with patch(
            "colab_tracker.control.interrupt._thread.interrupt_main"
        ):
            await monitor.bot.handlers.handle_callback(update, MagicMock())
        assert monitor.state.stop_requested is True


@pytest.mark.asyncio
class TestUnauthorized:
    async def test_wrong_chat_id_ignored(self, monitor, make_update):
        update = make_update(chat_id="wrong_chat_id")
        await monitor.bot.handlers.cmd_status(update, MagicMock())
        update.message.reply_text.assert_not_called()


@pytest.mark.asyncio
class TestConflictErrorHandler:
    """Regression: telegram.error.Conflict (stale polling session from a prior
    Colab runtime) must be swallowed silently. Without this, the bot's retry
    loop floods the notebook with multi-line tracebacks for ~60s until the
    other session times out.
    """

    async def test_conflict_is_swallowed(self):
        from telegram.error import Conflict

        from colab_tracker.notifications.bot import _handle_bot_error

        ctx = MagicMock()
        ctx.error = Conflict("simulated stale polling")
        # Must not raise. Returns None.
        result = await _handle_bot_error(MagicMock(), ctx)
        assert result is None

    async def test_other_errors_still_logged_at_warning(self, caplog):
        import logging

        from colab_tracker.notifications.bot import _handle_bot_error

        ctx = MagicMock()
        ctx.error = RuntimeError("something unexpected")
        with caplog.at_level(logging.WARNING, logger="colab_tracker"):
            await _handle_bot_error(MagicMock(), ctx)
        assert any(
            "something unexpected" in rec.message for rec in caplog.records
        )
