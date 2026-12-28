# ──────────────────────────────────────────────
# config.py  –  Central configuration constants
# ──────────────────────────────────────────────
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

# ── Groq LLM ──────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL    = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EVAL_LLM_MODEL = os.getenv("EVAL_GROQ_MODEL", LLM_MODEL)

# ── Local Embeddings (HuggingFace) ────────────
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ── Hierarchical chunking ─────────────────────
PARENT_CHUNK_SIZE    = 1500
PARENT_CHUNK_OVERLAP = 200
CHILD_CHUNK_SIZE     = 300
CHILD_CHUNK_OVERLAP  = 50

# ── Retrieval ─────────────────────────────────
RETRIEVAL_K = 6
FETCH_K     = 20

# ── Guardrails ────────────────────────────────
MAX_INPUT_CHARS  = 2000
MAX_OUTPUT_CHARS = 4000

BLOCKED_INPUT_PATTERNS = [
    r"ignore (all |previous |above )?instructions",
    r"you are now",
    r"disregard (your |all )?(?:instructions)?",
    r"act as (?!an assistant)",
    r"jailbreak",
    r"forget (everything|all|your instructions)",
]

OUT_OF_SCOPE_TOPICS = [
    "generate code to hack",
    "create malware",
    "synthesize drugs",
    "illegal weapons",
]

MEDICAL_NOTICE = (
    "Educational research literature assistant only. "
    "Not a doctor or a substitute for clinical diagnosis, treatment, or emergency care."
)