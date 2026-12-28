## Python Compatibility

MedRead is developed using Python 3.11.

Recommended Python version: 3.11.x

⚠️ Python 3.15 has not been tested with this project's
complete dependency stack and is currently not recommended.

Please use Python 3.11 to avoid potential compatibility issues.

# 🧬 GEN-02 — Medical Research Literature Assistant (MedRead)

## Live Demo

Try MedRead here: https://gen-02-medical-research-literature-13iy.onrender.com/

A Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **LangChain**, **FAISS**, **HuggingFace embeddings**, and **Groq** to summarize, compare, and cite findings from open-access PubMed Central (PMC) research papers and local documents.

> **Medical Disclaimer:** Educational research literature assistant only. Not a doctor or a substitute for clinical diagnosis, treatment, or emergency care. Heuristic guardrails are not medically validated, and real patient data should not be uploaded without proper authorization and privacy/security controls.

---

## ✨ Key Features

- **Open-Access PMC Ingestion (`pmc_ingest.py`)**
  - Fetches PMC articles via the **NCBI BioC JSON API** with an automatic **E-utilities XML (`efetch`) fallback**.
  - Includes a `search_pmc_articles()` helper for keyword/topic searching across open-access PMC articles.
- **Local Document Support (`chunking.py`)**
  - Upload and index local `.pdf`, `.docx`, `.txt`, and `.md` files directly from the sidebar.
- **Hierarchical Chunking & Retrieval (`vectorstore.py`, `rag_pipeline.py`)**
  - Splits documents into **child chunks** (~300 chars) for precise vector search and **parent chunks** (~1,500 chars) for richer LLM generation context.
  - Uses Maximal Marginal Relevance (MMR) retrieval with optional parent-chunk expansion.
- **Evidence-Grounded Answers & Citations**
  - Prompts the LLM to cite retrieved sources (`[1]`, `[2]`, ...) and link directly to original PMC articles.
  - Explicitly refuses to answer when evidence is missing (`"Insufficient evidence in the indexed papers."`).
- **Safety Guardrails (`guardrails.py`)**
  - Input checks for empty queries, length limits, prompt-injection patterns, out-of-scope requests, and urgent medical symptoms.
  - Output checks for empty responses, low context overlap, and refusal detection.
- **Optional 4-Metric RAG Evaluation (`evaluator.py`)**
  - LLM-as-judge scoring for **Faithfulness**, **Answer Relevance**, **Context Precision**, and **Context Recall**.

---

## 🗂️ Project Structure

```text
MedRead/
├── app.py               # Streamlit UI (sidebar ingestion, chat, sources, eval tabs)
├── chunking.py          # PDF/DOCX/TXT/MD extraction & hierarchical parent-child chunking
├── config.py            # Environment loading, model settings, chunk sizes & guardrail rules
├── evaluator.py         # Optional 4-metric RAG evaluation using Groq LLM-as-judge
├── guardrails.py        # Input & output safety checks
├── pmc_ingest.py        # PMC BioC JSON + XML fallback fetcher & keyword search helper
├── rag_pipeline.py      # End-to-end RAG orchestration & citation prompting
├── vectorstore.py       # Hierarchical FAISS vector store
├── requirements.txt     # Python dependencies
├── .env.example         # Safe template for environment variables
├── .gitignore           # Excludes .env, caches, logs, and virtual environments
└── instructions.txt     # Setup, verification, and troubleshooting guide
