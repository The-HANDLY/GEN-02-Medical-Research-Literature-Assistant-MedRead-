"""Retrieval helpers for single-paper and multi-paper PMC synthesis."""
from __future__ import annotations
from langchain_core.documents import Document

def retrieve_balanced_passages(store, indexed_pmcids: list[str], question: str, k_per_paper: int = 3, total_k: int = 8) -> list[Document]:
    if store is None or not indexed_pmcids:
        return []

    collected: list[Document] = []
    seen: set[str] = set()

    # Pull diverse passages per indexed paper first so cross-paper comparisons have evidence from each.
    for pmcid in indexed_pmcids:
        try:
            docs = store.max_marginal_relevance_search(
                question, k=k_per_paper, fetch_k=max(10, k_per_paper * 4), filter={"pmcid": pmcid}
            )
        except Exception:
            docs = []
        for d in docs:
            cid = d.metadata.get("chunk_id") or f"{d.metadata.get('pmcid')}:{hash(d.page_content)}"
            if cid not in seen:
                seen.add(cid)
                collected.append(d)

    # Top up with global MMR results.
    global_docs = store.max_marginal_relevance_search(question, k=total_k, fetch_k=total_k * 3)
    for d in global_docs:
        cid = d.metadata.get("chunk_id") or f"{d.metadata.get('pmcid')}:{hash(d.page_content)}"
        if cid not in seen:
            seen.add(cid)
            collected.append(d)
        if len(collected) >= total_k:
            break

    return collected[:total_k]