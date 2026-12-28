# ──────────────────────────────────────────────────────────────────────────────
# vectorstore.py  –  Pure-Python Hierarchical Vector Store (FAISS-free)
# Smart App Control friendly: no faiss-cpu, hnswlib, torch, or C++ .pyd/.dlls
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Set

from langchain_core.documents import Document

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]{2,}")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _cosine(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    # Iterate over smaller dict for speed
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b.get(tok, 0.0) for tok, val in vec_a.items())
    if dot == 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


class HierarchicalVectorStore:
    """
    Drop-in replacement for the FAISS-backed HierarchicalVectorStore.
    Uses pure-Python TF-IDF vectors + MMR diversity reranking so it runs
    cleanly under Windows Smart App Control with zero native DLL dependencies.
    """

    def __init__(self) -> None:
        self._parents: Dict[str, Document] = {}
        self._children: List[Document] = []
        self._child_tfs: List[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._child_vecs: List[Dict[str, float]] = []
        self._dirty: bool = False

    @property
    def is_empty(self) -> bool:
        return len(self._children) == 0

    @property
    def parent_count(self) -> int:
        return len(self._parents)

    @property
    def child_count(self) -> int:
        return len(self._children)

    def add_documents(self, parents: List[Document], children: List[Document]) -> None:
        for p in parents:
            cid = p.metadata.get("chunk_id")
            if cid:
                self._parents[cid] = p

        for c in children:
            tokens = _tokenize(c.page_content)
            tf = Counter(tokens)
            self._children.append(c)
            self._child_tfs.append(tf)
            for tok in tf.keys():
                self._df[tok] += 1

        self._dirty = True

    def _rebuild_vectors(self) -> None:
        n_docs = len(self._children)
        if n_docs == 0:
            self._child_vecs = []
            self._dirty = False
            return

        idf = {
            tok: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for tok, df in self._df.items()
        }
        vecs: List[Dict[str, float]] = []
        for tf in self._child_tfs:
            total = sum(tf.values()) or 1
            vec = {tok: (count / total) * idf.get(tok, 1.0) for tok, count in tf.items()}
            vecs.append(vec)

        self._child_vecs = vecs
        self._dirty = False

    def _vectorize_query(self, query: str) -> Dict[str, float]:
        n_docs = len(self._children)
        tf = Counter(_tokenize(query))
        total = sum(tf.values()) or 1
        vec: Dict[str, float] = {}
        for tok, count in tf.items():
            df = self._df.get(tok, 0)
            idf = math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            vec[tok] = (count / total) * idf
        return vec

    def mmr_search(
        self,
        query: str,
        k: int = 6,
        fetch_k: int = 20,
        lambda_mult: float = 0.65,
    ) -> List[Document]:
        if self.is_empty:
            return []
        if self._dirty:
            self._rebuild_vectors()

        q_vec = self._vectorize_query(query)
        scored = [
            (idx, _cosine(q_vec, self._child_vecs[idx]))
            for idx in range(len(self._children))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        candidates = scored[: max(k, fetch_k)]
        if not candidates:
            return []

        selected_indices: List[int] = []
        remaining = list(candidates)

        while remaining and len(selected_indices) < k:
            if not selected_indices:
                best_idx, _ = remaining.pop(0)
                selected_indices.append(best_idx)
                continue

            best_pos = 0
            best_score = -1e9
            for pos, (cand_idx, rel_score) in enumerate(remaining):
                max_sim = max(
                    _cosine(self._child_vecs[cand_idx], self._child_vecs[sel_idx])
                    for sel_idx in selected_indices
                )
                mmr_score = lambda_mult * rel_score - (1.0 - lambda_mult) * max_sim
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_pos = pos

            best_idx, _ = remaining.pop(best_pos)
            selected_indices.append(best_idx)

        return [self._children[i] for i in selected_indices]

    def get_parent_docs_for(self, child_docs: List[Document]) -> List[Document]:
        seen: Set[str] = set()
        result: List[Document] = []
        for doc in child_docs:
            pid = doc.metadata.get("parent_id")
            if pid and pid in self._parents and pid not in seen:
                seen.add(pid)
                result.append(self._parents[pid])
        return result

    def clear(self) -> None:
        self._parents.clear()
        self._children.clear()
        self._child_tfs.clear()
        self._df.clear()
        self._child_vecs.clear()
        self._dirty = False