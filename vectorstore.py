# vectorstore.py  –  Non-torch embeddings + FAISS vector store
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import HashingVectorizer


class LocalHashEmbeddings(Embeddings):
    """Lightweight offline embeddings without PyTorch (good for demos/testing)."""

    def __init__(self, n_features: int = 1024) -> None:
        self._vec = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        matrix = self._vec.transform(texts).toarray().astype(np.float32)
        return matrix.tolist()

    def embed_query(self, text: str) -> List[float]:
        vec = self._vec.transform([text]).toarray().astype(np.float32)[0]
        return vec.tolist()


def _build_embeddings() -> Embeddings:
    return LocalHashEmbeddings(n_features=1024)


class HierarchicalVectorStore:
    def __init__(self) -> None:
        self._embeddings: Embeddings = _build_embeddings()
        self._index: Optional[FAISS] = None
        self._parent_store: Dict[str, Document] = {}

    def add_documents(self, parents: List[Document], children: List[Document]) -> None:
        for doc in parents:
            self._parent_store[doc.metadata["chunk_id"]] = doc
        if not children:
            return
        if self._index is None:
            self._index = FAISS.from_documents(children, self._embeddings)
        else:
            self._index.add_documents(children)

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        return [] if self._index is None else self._index.similarity_search(query, k=k)

    def mmr_search(self, query: str, k: int = 6, fetch_k: int = 20) -> List[Document]:
        return [] if self._index is None else self._index.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)

    def get_parent(self, parent_id: str) -> Optional[Document]:
        return self._parent_store.get(parent_id)

    def get_parent_docs_for(self, child_docs: List[Document]) -> List[Document]:
        seen: set[str] = set()
        result: List[Document] = []
        for child in child_docs:
            pid = child.metadata.get("parent_id")
            if pid and pid not in seen:
                parent = self._parent_store.get(pid)
                if parent:
                    result.append(parent)
                    seen.add(pid)
        return result

    @property
    def is_empty(self) -> bool:
        return self._index is None

    def clear(self) -> None:
        self._index = None
        self._parent_store.clear()

    @property
    def parent_count(self) -> int:
        return len(self._parent_store)

    @property
    def child_count(self) -> int:
        return 0 if self._index is None else self._index.index.ntotal