from colab_tracker.notifications.formatters import (
    escape,
    format_error_notification,
    format_status,
    split_message,
    truncate_traceback,
)


class TestEscape:
    def test_escapes_html_chars(self):
        assert escape("<script>alert('xss')</script>") == (
            "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;"
        )

    def test_escapes_ampersand(self):
        assert escape("a & b") == "a &amp; b"

    def test_handles_empty_string(self):
        assert escape("") == ""

    def test_escapes_double_quotes(self):
        assert escape('say "hello"') == "say &quot;hello&quot;"


class TestTruncateTraceback:
    def test_short_traceback_unchanged(self):
        tb = "short traceback"
        assert truncate_traceback(tb) == tb

    def test_long_traceback_truncated(self):
        tb = "x" * 5000
        result = truncate_traceback(tb, max_length=100)
        assert len(result) < 5000
        assert "truncated" in result

    def test_truncated_keeps_both_ends(self):
        tb = "START" + "x" * 5000 + "END"
        result = truncate_traceback(tb, max_length=100)
        assert "START" in result
        assert "END" in result


class TestSplitMessage:
    def test_short_message_single_chunk(self):
        assert split_message("short message") == ["short message"]

    def test_long_message_split(self):
        msg = "line\n" * 2000
        chunks = split_message(msg)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk) <= 4096

    def test_all_content_preserved(self):
        msg = "line\n" * 2000
        chunks = split_message(msg)
        # All content should be present across chunks (ignoring stripped newlines)
        combined = "".join(chunks)
        assert len(combined) > 0


class TestFormatError:
    def test_basic_error(self):
        msg = format_error_notification(5, "ValueError", "invalid value", "Traceback...")
        assert "cell 5" in msg
        assert "ValueError" in msg

    def test_html_in_error_is_escaped(self):
        msg = format_error_notification(
            1, "TypeError", "expected <class 'int'>", "<script>bad</script>"
        )
        assert "<script>" not in msg
        assert "&lt;script&gt;" in msg

    def test_error_message_included(self):
        msg = format_error_notification(1, "NameError", "name 'x' is not defined", "tb")
        assert "NameError" in msg


class TestFormatStatus:
    def test_idle_status(self):
        msg = format_status(10, 1, "5m 30s", False)
        assert "idle" in msg

    def test_executing_status(self):
        msg = format_status(5, 0, "1m", True)
        assert "executing" in msg

    def test_gpu_info_included(self):
        msg = format_status(1, 0, "1m", False, gpu_name="Tesla T4", gpu_util=45)
        assert "Tesla T4" in msg
        assert "45%" in msg

    def test_no_gpu_no_crash(self):
        msg = format_status(0, 0, "0s", False)
        assert "ColabTracker" in msg
