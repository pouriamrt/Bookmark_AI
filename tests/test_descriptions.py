"""Tests for description generation."""

from types import SimpleNamespace

import pytest

from bookmark_app import descriptions
from bookmark_app.descriptions import generate_all_descriptions_sync


class FakeLLM:
    def __init__(self, fail_on=()):
        self.fail_on = fail_on
        self.prompts = []

    async def ainvoke(self, prompt):
        self.prompts.append(prompt)
        if any(f"Name: {name}\n" in prompt for name in self.fail_on):
            raise RuntimeError("quota")
        return SimpleNamespace(text="A description.")


@pytest.fixture(autouse=True)
def page_text(monkeypatch):
    async def fake_fetch(client, url):
        return "PAGE BODY" if url.endswith("/0") else ""

    monkeypatch.setattr(descriptions, "fetch_page_text", fake_fetch)


def _bookmarks(n):
    return [
        {"folder": "/F", "name": f"b{i}", "url": f"https://example.com/{i}"}
        for i in range(n)
    ]


def test_failed_bookmark_is_left_undescribed_and_retried_next_time():
    result = generate_all_descriptions_sync(_bookmarks(2), FakeLLM(fail_on=["b1"]))
    assert result[0]["description"] == "A description."
    assert "description" not in result[1]

    retry = FakeLLM()
    result = generate_all_descriptions_sync(result, retry)
    assert len(retry.prompts) == 1
    assert result[1]["description"] == "A description."


def test_empty_reply_counts_as_a_failure():
    class EmptyLLM:
        async def ainvoke(self, prompt):
            return SimpleNamespace(text="  ")

    assert "description" not in generate_all_descriptions_sync(
        _bookmarks(1), EmptyLLM()
    )[0]


def test_progress_callback_sees_finished_descriptions():
    bookmarks = _bookmarks(25)
    done = []
    generate_all_descriptions_sync(
        bookmarks,
        FakeLLM(),
        on_progress=lambda: done.append(sum("description" in b for b in bookmarks)),
    )
    assert done == [10, 20, 25]


def test_prompt_contains_page_text_when_available():
    llm = FakeLLM()
    generate_all_descriptions_sync(_bookmarks(2), llm)
    by_name = {("b0" if "Name: b0" in p else "b1"): p for p in llm.prompts}
    assert "PAGE BODY" in by_name["b0"]
    assert "not available" in by_name["b1"]
