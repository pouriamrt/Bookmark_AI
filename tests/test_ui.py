"""Tests for the chat streaming handler."""

from unittest.mock import MagicMock

from langchain_core.messages import AIMessageChunk

from bookmark_app.ui import _build_bot_response


def test_bot_response_streams_string_and_block_content():
    agent = MagicMock()
    agent.stream.return_value = [
        (AIMessageChunk(content=[{"type": "reasoning", "summary": []}]), {}),
        (AIMessageChunk(content=[{"type": "text", "text": "Hel", "index": 0}]), {}),
        (AIMessageChunk(content="lo"), {}),
    ]
    assert list(_build_bot_response(agent)("hi", [], 5)) == ["Hel", "Hello"]


def test_each_chat_sends_only_its_own_history():
    agent = MagicMock()
    agent.stream.return_value = []
    respond = _build_bot_response(agent)
    history = [
        {"role": "user", "content": [{"type": "text", "text": "find rust"}]},
        {"role": "assistant", "content": "1. Rust book", "metadata": None},
    ]
    list(respond("which folder?", history, 5))
    list(respond("new chat", [], 5))

    sent = [call.args[0]["messages"] for call in agent.stream.call_args_list]
    assert sent == [
        [
            {"role": "user", "content": "find rust"},
            {"role": "assistant", "content": "1. Rust book"},
            {"role": "user", "content": "which folder?"},
        ],
        [{"role": "user", "content": "new chat"}],
    ]
    assert all("config" not in call.kwargs for call in agent.stream.call_args_list)


def test_reply_cannot_load_remote_images():
    agent = MagicMock()
    agent.stream.return_value = [
        (AIMessageChunk(content="[ok](https://a.example) !!![y](//d.example) !"), {}),
        (AIMessageChunk(content='[x](https://b.example?q=1) <img src="//c.example">'), {}),
    ]
    final = list(_build_bot_response(agent)("hi", [], 5))[-1]
    assert "[ok](https://a.example)" in final
    assert "![" not in final
    assert "<" not in final
