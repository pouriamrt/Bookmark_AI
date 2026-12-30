"""FAISS vector store management."""

import hashlib
import logging
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from . import config

logger = logging.getLogger(__name__)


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
