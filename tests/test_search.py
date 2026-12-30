"""Tests for ranking and filtering search results."""

from unittest.mock import MagicMock

import pytest

from bookmark_app.vectorstore import bookmarks_to_documents, search


def _search(query, *rows, k=10):
    """Search (name, url, distance) rows and return the names found."""
    docs = bookmarks_to_documents([{"name": n, "url": u} for n, u, _ in rows])
    store = MagicMock()
    store.similarity_search_with_score.return_value = [
        (doc, distance) for doc, (_, _, distance) in zip(docs, rows, strict=True)
    ]
    return [d.page_content.split("\n")[0] for d in search(store, query, k)]


def test_bookmark_containing_the_query_words_moves_up():
    rows = [
        ("Hacking lessons", "https://a.example", 1.0),
        ("Coding interview question", "https://b.example", 1.1),
    ]
    assert _search("coding interview questions", *rows)[0] == rows[1][0]
    assert _search("???", *rows)[0] == rows[0][0]


def test_plural_and_singular_words_match():
    rows = [("Snake", "https://a.example", 1.0), ("Libraries", "https://b.example", 1.1)]
    assert _search("library", *rows)[0] == "Libraries"


def test_far_away_bookmarks_are_dropped_even_if_words_match():
    rows = [("Near", "https://a.example", 1.4), ("Bread", "https://b.example", 1.6)]
    assert _search("bread", *rows) == ["Near"]
    assert _search("bread", rows[1]) == []


@pytest.mark.parametrize(
    ("first", "second", "shown"),
    [
        ("https://github.com/a/b", "https://github.com/A/B/?utm_source=x&ref=y", 1),
        ("https://a.example/#", "http://www.a.example", 1),
        ("https://a.example/A", "https://a.example/a", 2),
        ("https://a.example/w?v=1", "https://a.example/w?v=2", 2),
        ("https://a.example/#one", "https://a.example/#two", 2),
        ("https://a.example/", "http://[broken", 2),
        ("https://gitlab.com/a?ref=main", "https://gitlab.com/a?ref=dev", 2),
    ],
)
def test_same_page_is_shown_once(first, second, shown):
    assert len(_search("x", ("One", first, 1.0), ("Two", second, 1.1))) == shown


def test_duplicates_do_not_use_up_the_limit():
    rows = [
        ("One", "https://a.example", 1.0),
        ("Copy", "https://a.example?utm_source=x", 1.1),
        ("Two", "https://b.example", 1.2),
    ]
    assert _search("x", *rows, k=2) == ["One", "Two"]
