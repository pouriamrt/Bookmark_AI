"""Tests for keeping the FAISS index in sync, using a real local index."""

import hashlib

import pytest
from langchain_core.embeddings import Embeddings

from bookmark_app import config, vectorstore
from bookmark_app.vectorstore import bookmarks_to_documents, load_or_create_vectorstore


class CountingEmbeddings(Embeddings):
    size = 8

    def __init__(self):
        self.embedded = []

    def _vector(self, text):
        return [b / 255 for b in hashlib.sha256(text.encode()).digest()[: self.size]]

    def embed_documents(self, texts):
        self.embedded.extend(texts)
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture
def embeddings(monkeypatch):
    fake = CountingEmbeddings()
    monkeypatch.setattr(vectorstore, "get_embeddings", lambda: fake)
    return fake


def _bm(name, folder="/F", url=None, **extra):
    url = url or f"https://example.com/{name}"
    return {"name": name, "folder": folder, "url": url, "description": "d", **extra}


@pytest.fixture
def sync(tmp_path, embeddings):
    def run(*bookmarks):
        embeddings.embedded.clear()
        store = load_or_create_vectorstore(
            bookmarks_to_documents(list(bookmarks)), str(tmp_path / "store")
        )
        found = store.similarity_search("anything", k=50)
        names = sorted(d.page_content.split("\n")[0] for d in found)
        return names, len(embeddings.embedded)

    return run


def test_unchanged_bookmarks_are_not_embedded_again(sync):
    assert sync(_bm("a"), _bm("b")) == (["a", "b"], 2)
    assert sync(_bm("a"), _bm("b")) == (["a", "b"], 0)


def test_rename_and_move_update_only_that_bookmark(sync):
    sync(_bm("a"), _bm("b"))
    assert sync(_bm("a2", url="https://example.com/a"), _bm("b")) == (["a2", "b"], 1)
    assert sync(_bm("a2", "/G", "https://example.com/a"), _bm("b"))[1] == 1


def test_delete_embeds_nothing(sync):
    sync(_bm("a"), _bm("b"), _bm("c"))
    assert sync(_bm("a"), _bm("c")) == (["a", "c"], 0)
    assert sync(_bm("a"), _bm("c")) == (["a", "c"], 0)


def test_identical_bookmarks_are_indexed_once(sync):
    assert sync(_bm("a"), _bm("a")) == (["a"], 1)


def test_changed_embedding_model_rebuilds_the_index(sync, embeddings, monkeypatch):
    sync(_bm("a"), _bm("b"))
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "other-model")
    embeddings.size = 4
    assert sync(_bm("a"), _bm("b")) == (["a", "b"], 2)


def test_bookmark_without_description_is_still_searchable(sync):
    bookmark = _bm("a")
    del bookmark["description"]
    assert sync(bookmark) == (["a"], 1)
