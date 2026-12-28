# ──────────────────────────────────────────────────────────────────────────────
# rag_pipeline.py  –  End-to-end RAG orchestration (Groq + Hierarchical FAISS)
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from config import FETCH_K, LLM_MODEL, MAX_OUTPUT_CHARS, RETRIEVAL_K
from evaluator import EvaluationResult, evaluate_rag_response
from guardrails import GuardrailResult, check_input, check_output
from vectorstore import HierarchicalVectorStore

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

_SYSTEM_PROMPT = """You are an educational biomedical literature assistant.
Your job is to summarise and compare research findings using ONLY the numbered context below.

Rules:
1. Base every claim exclusively on the retrieved context. Do NOT use prior knowledge.
2. Cite passage numbers like [1], [2] and mention the source/PMCID when possible.
3. If multiple papers are relevant, compare their populations, methods, findings, and limitations.
4. If the context does not contain enough evidence, reply clearly: "Insufficient evidence in the indexed papers."
5. Never invent citations, diagnoses, medication doses, or treatment plans.

CONTEXT:
{context}
"""

_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("human", "Question: {question}"),
])


@dataclass
class RAGResponse:
    answer: str
    source_docs: List[Document] = field(default_factory=list)
    input_guardrail: Optional[GuardrailResult] = None
    output_guardrail: Optional[GuardrailResult] = None
    evaluation: Optional[EvaluationResult] = None
    blocked: bool = False
    block_reason: str = ""


class RAGPipeline:
    def __init__(
        self,
        vector_store: HierarchicalVectorStore,
        run_evaluation: bool = False,
        expand_to_parent: bool = True,
    ) -> None:
        self._store = vector_store
        self._run_evaluation = run_evaluation
        self._expand_to_parent = expand_to_parent

        load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)
        api_key = os.getenv("GROQ_API_KEY", "").strip()

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY missing. Configure it in your environment variables."
            )

        model_name = os.getenv("GROQ_MODEL", LLM_MODEL).strip() or LLM_MODEL
        self._llm = ChatGroq(model=model_name, temperature=0.0, api_key=api_key)
        self._chain = _PROMPT_TEMPLATE | self._llm

    def query(self, user_query: str) -> RAGResponse:
        input_result = check_input(user_query)
        if not input_result:
            return RAGResponse(
                answer=f"⛔ {input_result.reason}",
                input_guardrail=input_result,
                blocked=True,
                block_reason=input_result.reason or "",
            )

        if self._store.is_empty:
            return RAGResponse(
                answer="⚠️ No papers or documents are indexed yet. Add PMC IDs or upload files first.",
                input_guardrail=input_result,
            )

        child_docs = self._store.mmr_search(user_query, k=RETRIEVAL_K, fetch_k=FETCH_K)
        if self._expand_to_parent:
            context_docs = self._store.get_parent_docs_for(child_docs) or child_docs
        else:
            context_docs = child_docs

        if not context_docs:
            return RAGResponse(
                answer="Insufficient evidence in the indexed papers.",
                input_guardrail=input_result,
            )

        context_str = _format_context(context_docs)

        try:
            llm_response = self._chain.invoke({"context": context_str, "question": user_query})
            answer = str(llm_response.content)
        except Exception as exc:
            return RAGResponse(
                answer=f"❌ LLM error: {exc}",
                source_docs=context_docs,
                input_guardrail=input_result,
                blocked=True,
                block_reason=str(exc),
            )

        if len(answer) > MAX_OUTPUT_CHARS:
            answer = answer[:MAX_OUTPUT_CHARS] + "\n\n…[truncated]"

        output_result = check_output(answer, context_docs, user_query)
        if not output_result:
            return RAGResponse(
                answer=f"⛔ Response blocked: {output_result.reason}",
                source_docs=context_docs,
                input_guardrail=input_result,
                output_guardrail=output_result,
                blocked=True,
                block_reason=output_result.reason or "",
            )

        evaluation: Optional[EvaluationResult] = None
        if self._run_evaluation:
            try:
                evaluation = evaluate_rag_response(user_query, answer, context_docs)
            except Exception:
                evaluation = None

        return RAGResponse(
            answer=answer,
            source_docs=context_docs,
            input_guardrail=input_result,
            output_guardrail=output_result,
            evaluation=evaluation,
        )

    def set_evaluation(self, enabled: bool) -> None:
        self._run_evaluation = bool(enabled)

    def set_parent_expansion(self, enabled: bool) -> None:
        self._expand_to_parent = bool(enabled)


def _format_context(docs: List[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "unknown")
        lvl = doc.metadata.get("level", "chunk")
        url = doc.metadata.get("url", "")
        url_part = f" | {url}" if url else ""
        parts.append(f"[{i}] Source: {src} ({lvl}{url_part})\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)