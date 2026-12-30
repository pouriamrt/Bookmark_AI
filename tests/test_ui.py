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
