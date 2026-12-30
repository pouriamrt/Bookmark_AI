"""End-to-end test of the MCP server through a real client session."""

import asyncio
import time
from unittest.mock import MagicMock

from langchain_core.documents import Document
from mcp import Client

from bookmark_app import mcp_server


def _bookmark(name: str, folder: str) -> dict:
    return {
        "folder": folder,
        "name": name,
        "url": f"https://example.com/{name}",
        "description": f"About {name}.",
    }


def test_tools_resource_and_prompt_over_mcp(monkeypatch):
    store = MagicMock()
    store.similarity_search.return_value = [
        Document(
            page_content="Alpha\nFolder: /A\n\nAbout Alpha.",
            metadata={"source": "https://example.com/Alpha", "folder": "/A"},
        )
    ]
    first = ([_bookmark("Alpha", "/A")], store, ["/A"])
    second = (first[0] + [_bookmark("Beta", "/B")], store, ["/A", "/B"])
    builds = iter([first, second])
    monkeypatch.setattr(mcp_server, "_build_app_state", lambda: next(builds))
    monkeypatch.setattr(mcp_server.config, "load_env", lambda: None)
    monkeypatch.setattr(mcp_server.config, "validate_config", lambda: None)

    async def folders(client: Client) -> str:
        result = await client.read_resource("bookmarks://folders")
        return result.contents[0].text

    async def call(client: Client, tool: str, **args) -> str:
        result = await client.call_tool(tool, args)
        assert not result.is_error, result.content
        return result.content[0].text

    async def scenario() -> None:
        async with Client(mcp_server.mcp) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert set(tools) == {
                "search_bookmarks",
                "list_bookmarks",
                "get_bookmark_stats",
                "refresh_bookmarks",
            }
            assert "ctx" not in tools["search_bookmarks"].input_schema["properties"]

            assert "Alpha" in await call(client, "search_bookmarks", query="a")
            assert "Alpha" in await call(client, "list_bookmarks", folder="/A")
            assert "1" in await call(client, "get_bookmark_stats")
            assert await folders(client) == "/A"

            assert "2 bookmarks" in await call(client, "refresh_bookmarks")
            assert await folders(client) == "/A\n/B"

            prompt = await client.get_prompt("find_bookmarks", {"topic": "rust"})
            assert "rust" in prompt.messages[0].content.text

    asyncio.run(scenario())


def test_overlapping_refreshes_run_one_at_a_time(monkeypatch):
    running = []
    overlaps = []

    def build():
        overlaps.append(bool(running))
        running.append(1)
        time.sleep(0.05)
        running.pop()
        return [], MagicMock(), []

    monkeypatch.setattr(mcp_server, "_build_app_state", build)
    monkeypatch.setattr(mcp_server.config, "load_env", lambda: None)
    monkeypatch.setattr(mcp_server.config, "validate_config", lambda: None)

    async def scenario() -> None:
        async with Client(mcp_server.mcp) as client:
            await asyncio.gather(
                *(client.call_tool("refresh_bookmarks", {}) for _ in range(3))
            )

    asyncio.run(scenario())
    assert overlaps == [False] * 4
