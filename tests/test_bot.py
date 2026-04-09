from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from colab_tracker.config.settings import ColabTrackerSettings
from colab_tracker.core.state import SharedState
from colab_tracker.notifications.handlers import CommandHandlers


def make_handlers(chat_id: str = "123456") -> CommandHandlers:
    state = SharedState()
    gpu_monitor = MagicMock()
    gpu_monitor.get_stats.return_value = None
    notifier = MagicMock()
    settings = ColabTrackerSettings(auto_disconnect=False)
    return CommandHandlers(
        state=state,
        gpu_monitor=gpu_monitor,
        notifier=notifier,
        chat_id=chat_id,
        settings=settings,
    )


def make_update(chat_id: str = "123456") -> MagicMock:
    update = MagicMock()
    update.effective_chat.id = int(chat_id)
    update.message.reply_text = AsyncMock()
    query = MagicMock()
    query.answer = AsyncMock()
    query.edit_message_reply_markup = AsyncMock()
    update.callback_query = query
    return update


class TestCmdStart:
    @pytest.mark.asyncio
    async def test_authorized_sends_welcome(self):
        handlers = make_handlers("123456")
        update = make_update("123456")
        await handlers.cmd_start(update, MagicMock())
        update.message.reply_text.assert_called_once()
        text = update.message.reply_text.call_args[0][0]
        assert "ColabTracker" in text
        assert "/status" in text
        assert "/stop" in text
        assert "/kill" in text
        assert "/newchat" in text

    @pytest.mark.asyncio
    async def test_unauthorized_ignored(self):
        handlers = make_handlers("123456")
        update = make_update("999999")
        await handlers.cmd_start(update, MagicMock())
        update.message.reply_text.assert_not_called()


class TestCmdStop:
    @pytest.mark.asyncio
    async def test_no_executing_cell(self):
        handlers = make_handlers()
        update = make_update()
        handlers.state.is_executing = False
        await handlers.cmd_stop(update, MagicMock())
        text = update.message.reply_text.call_args[0][0]
        assert "No cell" in text

    @pytest.mark.asyncio
    async def test_interrupts_main_thread(self):
        handlers = make_handlers()
        update = make_update()
        handlers.state.is_executing = True
        with patch("colab_tracker.notifications.handlers._thread.interrupt_main") as mock_int:
            await handlers.cmd_stop(update, MagicMock())
            mock_int.assert_called_once()
        assert handlers.state.stop_requested is True


class TestCmdNewchat:
    @pytest.mark.asyncio
    async def test_resets_state(self):
        handlers = make_handlers()
        update = make_update()
        handlers.state.cells_completed = 5
        handlers.state.cells_failed = 2
        await handlers.cmd_newchat(update, MagicMock())
        assert handlers.state.cells_completed == 0
        assert handlers.state.cells_failed == 0
        update.message.reply_text.assert_called_once()

    @pytest.mark.asyncio
    async def test_unauthorized_ignored(self):
        handlers = make_handlers("123456")
        update = make_update("999999")
        handlers.state.cells_completed = 5
        await handlers.cmd_newchat(update, MagicMock())
        assert handlers.state.cells_completed == 5  # unchanged


class TestHandleCallback:
    @pytest.mark.asyncio
    async def test_keepalive_cancels_timer(self):
        import threading

        handlers = make_handlers()
        update = make_update()
        update.callback_query.data = "keepalive"

        timer = MagicMock(spec=threading.Timer)
        handlers.state.keepalive_timer = timer

        await handlers.handle_callback(update, MagicMock())

        timer.cancel.assert_called_once()
        assert handlers.state.keepalive_timer is None

    @pytest.mark.asyncio
    async def test_kill_cancels_timer_and_disconnects(self):
        import threading

        handlers = make_handlers()
        update = make_update()
        update.callback_query.data = "kill"

        timer = MagicMock(spec=threading.Timer)
        handlers.state.keepalive_timer = timer

        with patch("colab_tracker.notifications.handlers.disconnect_gpu") as mock_disc:
            await handlers.handle_callback(update, MagicMock())
            mock_disc.assert_called_once()

        timer.cancel.assert_called_once()
        assert handlers.state.keepalive_timer is None

    @pytest.mark.asyncio
    async def test_summary_sends_message(self):
        handlers = make_handlers()
        update = make_update()
        update.callback_query.data = "summary"

        await handlers.handle_callback(update, MagicMock())
        handlers.notifier.send_message.assert_called_once()

    @pytest.mark.asyncio
    async def test_unauthorized_rejected(self):
        handlers = make_handlers("123456")
        update = make_update("999999")
        update.callback_query.data = "summary"
        await handlers.handle_callback(update, MagicMock())
        update.callback_query.answer.assert_called_once_with("Not authorized")
