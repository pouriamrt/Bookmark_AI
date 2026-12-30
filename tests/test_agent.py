"""Tests for the chat agent's tools."""

from unittest.mock import MagicMock

from bookmark_app import agent


def test_retrieve_says_when_nothing_matches():
    store = MagicMock()
    store.similarity_search_with_score.return_value = []
    retrieve = agent.create_retrieve_tool(store)
    assert retrieve.invoke({"query": "bread"}) == "No bookmarks found."


def test_agent_can_count_past_the_retrieval_limit(monkeypatch):
    create = MagicMock()
    monkeypatch.setattr(agent, "create_react_agent", create)
    bookmarks = [
        {"name": f"MCP {i}", "url": f"https://{i}.example", "folder": "/LLM"}
        for i in range(30)
    ]
    agent.create_agent(MagicMock(), MagicMock(), bookmarks)

    tools = {t.name: t for t in create.call_args.args[1]}
    assert set(tools) == {"retrieve", "list_bookmarks", "get_bookmark_stats"}
    listed = tools["list_bookmarks"].invoke({"keyword": "mcp"})
    assert listed.startswith("Found 30 matching bookmarks, showing 20.")
    assert "Total bookmarks: 30" in tools["get_bookmark_stats"].invoke({})
