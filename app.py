# ──────────────────────────────────────────────────────────────────────────────
# app.py  –  Streamlit UI for the GEN-02 PMC Medical Research RAG Assistant
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from chunking import process_pmc_article, process_uploaded_file
from config import (
    CHILD_CHUNK_SIZE,
    EMBED_MODEL,
    LLM_MODEL,
    MEDICAL_NOTICE,
    PARENT_CHUNK_SIZE,
    RETRIEVAL_K,
)
from pmc_ingest import fetch_pmc_article
from rag_pipeline import RAGPipeline
from vectorstore import HierarchicalVectorStore

st.set_page_config(
    page_title="GEN-02 PMC RAG Assistant",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = HierarchicalVectorStore()
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "indexed_sources" not in st.session_state:
        # name/pmcid -> {"label": str, "url": str | None, "license": str | None}
        st.session_state.indexed_sources = {}
    if "run_eval" not in st.session_state:
        st.session_state.run_eval = False
    if "expand_parents" not in st.session_state:
        st.session_state.expand_parents = True


_init_state()


def _get_pipeline() -> RAGPipeline:
    if st.session_state.pipeline is None:
        st.session_state.pipeline = RAGPipeline(
            st.session_state.vector_store,
            run_evaluation=st.session_state.run_eval,
            expand_to_parent=st.session_state.expand_parents,
        )
    return st.session_state.pipeline


def _render_meta(meta: dict) -> None:
    if not meta:
        return

    for w in meta.get("warnings", []):
        st.warning(w)

    source_docs = meta.get("source_docs", [])
    evaluation = meta.get("evaluation")
    elapsed = meta.get("elapsed")

    tab_labels = []
    if source_docs:
        tab_labels.append("📄 Sources")
    if evaluation:
        tab_labels.append("📊 Evaluation")

    if tab_labels:
        tabs = st.tabs(tab_labels)
        idx = 0

        if source_docs:
            with tabs[idx]:
                for i, doc in enumerate(source_docs, 1):
                    src = doc.metadata.get("source", "unknown")
                    lvl = doc.metadata.get("level", "chunk")
                    url = doc.metadata.get("url")
                    with st.expander(f"[{i}] {src}  •  {lvl}", expanded=False):
                        if url:
                            st.markdown(f"[Open original PMC article]({url})")
                        st.text(doc.page_content[:800])
            idx += 1

        if evaluation:
            with tabs[idx]:
                overall = evaluation.overall_score
                if overall is not None:
                    colour = "green" if overall >= 0.7 else "orange" if overall >= 0.4 else "red"
                    st.markdown(
                        f"**Overall Score: <span style='color:{colour};font-size:1.3em'>{overall:.2f}</span>**",
                        unsafe_allow_html=True,
                    )
                df = evaluation.to_dataframe()
                st.dataframe(df[["Metric", "Score", "Interpretation"]], use_container_width=True, hide_index=True)
                with st.expander("🔍 LLM-Judge Reasoning", expanded=False):
                    for _, row in df[df["Metric"] != "Overall Score"].iterrows():
                        st.markdown(f"**{row['Metric']}**")
                        st.caption(row["Details"])

    if elapsed is not None:
        st.caption(f"⏱ Response time: {elapsed:.1f}s")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🧬 PMC RAG Assistant")
    st.caption("Powered by Groq + HuggingFace + FAISS")
    st.divider()

    # 1. PMC Open Access Articles
    st.subheader("🔬 Load PMC Articles")
    pmc_text = st.text_area(
        "PMC IDs (one per line or comma-separated)",
        height=95,
        placeholder="PMC3206458\nPMC7054940",
    )
    if st.button("Load PMC Articles", type="primary", use_container_width=True):
        ids = list(dict.fromkeys(x.strip().upper() for x in pmc_text.replace(",", "\n").splitlines() if x.strip()))
        if not ids:
            st.error("Enter at least one PMCID.")
        elif len(ids) > 5:
            st.error("Add at most 5 PMCIDs per batch.")
        else:
            with st.spinner(f"Fetching & indexing {len(ids)} PMC article(s)…"):
                for ident in ids:
                    if ident in st.session_state.indexed_sources:
                        continue
                    try:
                        full_text, pmc_meta = fetch_pmc_article(ident)
                        parents, children = process_pmc_article(full_text, pmc_meta)
                        st.session_state.vector_store.add_documents(parents, children)
                        st.session_state.indexed_sources[ident] = {
                            "label": f"{ident} — {pmc_meta['title']}",
                            "url": pmc_meta["url"],
                            "license": pmc_meta["license"],
                        }
                        st.success(f"✅ **{ident}** — {len(parents)} parent / {len(children)} child chunks")
                    except Exception as exc:
                        st.error(f"❌ {ident}: {exc}")

    # 2. Optional local file upload (same as app_2.py)
    st.subheader("📂 Or Upload Local Files")
    uploaded = st.file_uploader(
        "Supported: TXT, PDF, DOCX, MD",
        type=["txt", "pdf", "docx", "md"],
        accept_multiple_files=True,
    )
    if uploaded:
        new_files = [f for f in uploaded if f.name not in st.session_state.indexed_sources]
        if new_files:
            with st.spinner(f"Processing {len(new_files)} file(s)…"):
                for uf in new_files:
                    try:
                        parents, children = process_uploaded_file(uf.read(), uf.name)
                        st.session_state.vector_store.add_documents(parents, children)
                        st.session_state.indexed_sources[uf.name] = {
                            "label": uf.name,
                            "url": None,
                            "license": None,
                        }
                        st.success(f"✅ **{uf.name}** — {len(parents)} parent / {len(children)} child chunks")
                    except ValueError as exc:
                        st.error(f"❌ {uf.name}: {exc}")

    # Indexed list + counts
    if st.session_state.indexed_sources:
        st.divider()
        st.subheader("📄 Indexed Sources")
        for info in st.session_state.indexed_sources.values():
            if info["url"]:
                st.markdown(f"- [{info['label']}]({info['url']})")
            else:
                st.markdown(f"- `{info['label']}`")

        vs = st.session_state.vector_store
        c1, c2 = st.columns(2)
        c1.metric("Parent Chunks", vs.parent_count)
        c2.metric("Child Chunks", vs.child_count)

        if st.button("🗑️ Clear Sources", use_container_width=True):
            st.session_state.vector_store.clear()
            st.session_state.indexed_sources.clear()
            st.session_state.chat_history.clear()
            st.rerun()

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")
    run_eval = st.toggle(
        "Enable RAG Evaluation",
        value=st.session_state.run_eval,
        help="Score each response on Faithfulness, Answer Relevance, Context Precision, and Context Recall.",
    )
    if run_eval != st.session_state.run_eval:
        st.session_state.run_eval = run_eval
        if st.session_state.pipeline is not None:
            st.session_state.pipeline.set_evaluation(run_eval)

    expand_parents = st.toggle(
        "Expand to Parent Chunks",
        value=st.session_state.expand_parents,
        help="Expand retrieved child chunks to their parent passage before sending to the LLM.",
    )
    if expand_parents != st.session_state.expand_parents:
        st.session_state.expand_parents = expand_parents
        if st.session_state.pipeline is not None:
            st.session_state.pipeline.set_parent_expansion(expand_parents)

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history.clear()
        st.rerun()

    st.divider()
    st.subheader("🔧 Configuration")
    st.markdown(f"**LLM:** `{LLM_MODEL}`")
    st.markdown(f"**Embeddings:** `{EMBED_MODEL}`")
    st.markdown(f"**Chunk sizes:** parent=`{PARENT_CHUNK_SIZE}` / child=`{CHILD_CHUNK_SIZE}`")
    st.markdown(f"**Retrieval K:** `{RETRIEVAL_K}`")


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🧬 Medical Research Literature Assistant (GEN-02)")
st.caption(MEDICAL_NOTICE)

with st.expander("ℹ️ How Hierarchical Chunking Works", expanded=False):
    st.markdown(
        """
| Level | Approximate Size | Role |
|-------|-----------------|------|
| **Parent chunk** | ~1 500 chars | Broad context stored for generation |
| **Child chunk**  | ~300 chars   | Precise units used for vector search |

**Retrieval flow:** Query → MMR search on child chunks → Expand to parent passages → Groq LLM synthesis with citations.
        """
    )

st.divider()

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            _render_meta(msg["meta"])

input_disabled = st.session_state.vector_store.is_empty

if user_prompt := st.chat_input(
    "Ask a question or compare findings across your indexed PMC papers…",
    disabled=input_disabled,
):
    st.session_state.chat_history.append({"role": "user", "content": user_prompt, "meta": None})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        try:
            pipeline = _get_pipeline()
            with st.spinner("Retrieving context and generating answer…"):
                t0 = time.perf_counter()
                response = pipeline.query(user_prompt)
                elapsed = time.perf_counter() - t0

            st.markdown(response.answer)

            warnings: list[str] = []
            if response.input_guardrail and response.input_guardrail.warnings:
                warnings.extend(response.input_guardrail.warnings)
            if response.output_guardrail and response.output_guardrail.warnings:
                warnings.extend(response.output_guardrail.warnings)

            meta = {
                "warnings": warnings,
                "evaluation": response.evaluation,
                "source_docs": response.source_docs,
                "elapsed": elapsed,
            }
            _render_meta(meta)
            st.session_state.chat_history.append({"role": "assistant", "content": response.answer, "meta": meta})
        except Exception as exc:
            err = f"❌ {exc}"
            st.error(err)
            st.session_state.chat_history.append({"role": "assistant", "content": err, "meta": None})

if not st.session_state.indexed_sources and not st.session_state.chat_history:
    st.info("👈 Load one or more PMC IDs (e.g. `PMC6267067`) or upload local files in the sidebar to get started.", icon="🧬")