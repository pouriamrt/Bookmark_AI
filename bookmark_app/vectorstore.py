"""FAISS vector store management."""

import hashlib
import logging
import math
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from . import config

logger = logging.getLogger(__name__)

# Measured with text-embedding-3-large on 1,692 bookmarks: right answers are
# almost always closer than this, unrelated topics almost never are.
MAX_DISTANCE = 1.45
# How much closer a bookmark counts if it contains every word of the query.
WORD_MATCH_BONUS = 0.5
# Closest bookmarks to rank; more did not improve results.
CANDIDATES = 50


def get_embeddings() -> OpenAIEmbeddings:
    """Create an ``OpenAIEmbeddings`` instance with the configured model."""
    return OpenAIEmbeddings(model=config.EMBEDDING_MODEL)


def bookmarks_to_documents(bookmarks: list[dict]) -> list[Document]:
    """Convert bookmark dicts into LangChain ``Document`` objects."""
    docs: list[Document] = []
    for bm in bookmarks:
        folder = bm.get("folder", "")
        page_content = f"{bm['name']}\nFolder: {folder}\n\n{bm.get('description', '')}"
        metadata = {"source": bm["url"], "folder": folder}
        docs.append(Document(page_content=page_content, metadata=metadata))
    return docs


def _document_id(doc: Document) -> str:
    """Hash everything the vector depends on, so any change gives a new ID."""
    parts = (config.EMBEDDING_MODEL, doc.metadata["source"], doc.page_content)
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def load_or_create_vectorstore(
    documents: list[Document],
    store_dir: str | None = None,
) -> FAISS:
    """Load the FAISS index and sync it with *documents*, or create it.

    Only new or changed documents are embedded; outdated ones are removed.
    """
    store_path = Path(store_dir or config.VECTOR_STORE_DIR)
    embeddings = get_embeddings()
    wanted = {_document_id(d): d for d in documents}

    if (store_path / "index.faiss").exists():
        vector_store = FAISS.load_local(
            store_path, embeddings, allow_dangerous_deserialization=True,
        )
        indexed = set(vector_store.index_to_docstore_id.values())
        stale = indexed - wanted.keys()
        new = [doc_id for doc_id in wanted if doc_id not in indexed]
        if not stale and not new:
            logger.info("Vector store is up to date")
            return vector_store
        # No overlap means an older index format or another embedding model,
        # whose vectors may have a different size: rebuild instead of updating.
        if indexed & wanted.keys():
            logger.info(
                "Updating vector store: %d added, %d removed", len(new), len(stale),
            )
            if stale:
                vector_store.delete(list(stale))
            if new:
                vector_store.add_documents([wanted[i] for i in new], ids=new)
            vector_store.save_local(store_path)
            return vector_store

    logger.info("Creating new vector store with %d documents", len(wanted))
    vector_store = FAISS.from_documents(
        list(wanted.values()), embeddings, ids=list(wanted),
    )
    vector_store.save_local(store_path)
    return vector_store


def _page_key(url: str) -> tuple:
    """Identify the page behind *url*, ignoring tracking parameters."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return (url,)
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/")
    ignored = set()
    if host == "github.com":
        path = path.lower()
        ignored = {"ref"}  # elsewhere it can name a branch
    query = tuple(
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if name not in ignored and not name.startswith("utm_")
    )
    return host, path, query, parts.fragment


def _words(text: str) -> set[str]:
    """Split *text* into lowercase words, treating plurals as singular."""
    found = re.findall(r"[^\W_]+", re.sub(r"ies\b", "y", text.lower()))
    return {word.removesuffix("s") if len(word) > 3 else word for word in found}


def search(vector_store: FAISS, query: str, k: int) -> list[Document]:
    """Return up to *k* bookmarks for *query*, best first; none if none are close.

    Ranks by meaning plus shared words, and shows each page once.
    """
    candidates = [
        (doc, distance, _words(doc.page_content))
        for doc, distance in vector_store.similarity_search_with_score(
            query, k=CANDIDATES,
        )
    ]
    # Words that few candidates contain say more about which one is meant.
    weights = {
        word: math.log(
            1 + len(candidates) / (1 + sum(word in words for _, _, words in candidates))
        )
        for word in _words(query)
    }
    total = sum(weights.values()) or 1

    def score(candidate: tuple[Document, float, set[str]]) -> float:
        _, distance, words = candidate
        matched = sum(weights[word] for word in weights.keys() & words)
        return distance - WORD_MATCH_BONUS * matched / total

    pages: dict[tuple, Document] = {}
    for doc, distance, _ in sorted(candidates, key=score):
        if distance <= MAX_DISTANCE:
            pages.setdefault(_page_key(doc.metadata["source"]), doc)
    return list(pages.values())[:k]
