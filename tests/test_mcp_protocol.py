"""End-to-end test of the MCP server through a real client session."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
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
    alpha = Document(
        page_content="Alpha\nFolder: /A\n\nAbout Alpha.",
        metadata={"source": "https://example.com/Alpha", "folder": "/A"},
    )
    store.similarity_search_with_score.return_value = [(alpha, 1.0)]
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


def test_failed_refresh_says_why_and_keeps_serving(monkeypatch):
    first = ([_bookmark("Alpha", "/A")], MagicMock(), ["/A"])
    build = MagicMock(side_effect=[first, ValueError("no bookmarks")])
    monkeypatch.setattr(mcp_server, "_build_app_state", build)
    monkeypatch.setattr(mcp_server.config, "load_env", lambda: None)
    monkeypatch.setattr(mcp_server.config, "validate_config", lambda: None)

    async def scenario() -> None:
        async with Client(mcp_server.mcp) as client:
            failed = await client.call_tool("refresh_bookmarks", {})
            assert failed.is_error
            assert "no bookmarks" in failed.content[0].text
            listed = await client.call_tool("list_bookmarks", {})
            assert "Alpha" in listed.content[0].text

    asyncio.run(scenario())


def test_overlapping_builds_run_one_at_a_time(monkeypatch):
    running = []
    overlaps = []

    def describe(bookmarks, on_progress):
        overlaps.append(bool(running))
        running.append(1)
        time.sleep(0.05)
        running.pop()
        return bookmarks

    monkeypatch.setattr(
        mcp_server, "load_chrome_bookmarks", lambda: [_bookmark("Alpha", "/A")]
    )
    monkeypatch.setattr(mcp_server, "load_cache", lambda path: [])
    monkeypatch.setattr(mcp_server, "save_cache", lambda bookmarks, path: None)
    monkeypatch.setattr(mcp_server, "generate_all_descriptions_sync", describe)
    monkeypatch.setattr(mcp_server, "load_or_create_vectorstore", MagicMock())

    with ThreadPoolExecutor(3) as pool:
        for future in [pool.submit(mcp_server._build_app_state) for _ in range(3)]:
            future.result()
    assert overlaps == [False] * 3
