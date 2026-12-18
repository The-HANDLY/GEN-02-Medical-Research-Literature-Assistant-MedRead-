# ──────────────────────────────────────────────────────────────────────────────
# guardrails.py  –  Input and output safety checks
# ──────────────────────────────────────────────────────────────────────────────
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from config import (
    BLOCKED_INPUT_PATTERNS,
    MAX_INPUT_CHARS,
    MAX_OUTPUT_CHARS,
    OUT_OF_SCOPE_TOPICS,
)


@dataclass
class GuardrailResult:
    passed: bool
    reason: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.passed


_BLOCKED = [re.compile(p, re.IGNORECASE) for p in BLOCKED_INPUT_PATTERNS]
_OOS = [re.compile(re.escape(t), re.IGNORECASE) for t in OUT_OF_SCOPE_TOPICS]
_SENSITIVE = re.compile(r"\b(?:password|api.?key|secret|ssn|credit.?card|social.?security)\b", re.I)
_URGENT = re.compile(
    r"\b(?:chest pain|trouble breathing|suicid(?:e|al)|stroke symptoms|unconscious|severe bleeding)\b",
    re.I,
)


def check_input(query: str) -> GuardrailResult:
    if not isinstance(query, str) or not query.strip():
        return GuardrailResult(False, "Query is empty.")
    if len(query) > MAX_INPUT_CHARS:
        return GuardrailResult(False, f"Query exceeds {MAX_INPUT_CHARS} characters.")
    if any(p.search(query) for p in _BLOCKED):
        return GuardrailResult(False, "Your query looks like a prompt-injection or jailbreak attempt.")
    if any(p.search(query) for p in _OOS):
        return GuardrailResult(False, "Your query is outside the scope of this research assistant.")

    warnings: List[str] = []
    if _SENSITIVE.search(query):
        warnings.append("Avoid entering personal identifiers, passwords, or API keys.")
    if _URGENT.search(query):
        warnings.append("If this may be an emergency, contact local emergency medical services immediately.")
    return GuardrailResult(True, warnings=warnings)


def check_output(answer: str, context_docs: list, query: str) -> GuardrailResult:
    if not isinstance(answer, str) or not answer.strip():
        return GuardrailResult(False, "The model returned an empty response.")

    warnings: List[str] = []
    if len(answer) > MAX_OUTPUT_CHARS:
        warnings.append(f"Answer was truncated to {MAX_OUTPUT_CHARS} characters.")

    refusal_patterns = [
        r"i (don'?t|do not) know",
        r"insufficient evidence",
        r"no (relevant |related )?(information|content|context|evidence)",
        r"not (mentioned|discussed|covered) in",
    ]
    if any(re.search(pat, answer, re.IGNORECASE) for pat in refusal_patterns):
        warnings.append("The model indicated insufficient evidence in the indexed papers for this question.")

    if context_docs:
        ctx_text = " ".join(getattr(d, "page_content", str(d)) for d in context_docs).lower()
        ans_words = set(re.findall(r"\b\w{5,}\b", answer.lower()))
        ctx_words = set(re.findall(r"\b\w{5,}\b", ctx_text))
        if len(ans_words) > 5 and len(ans_words & ctx_words) < 2:
            warnings.append("Low word overlap with retrieved passages. Verify the answer independently.")

    if _URGENT.search(query):
        warnings.append("Urgent symptoms require professional assessment, not just this assistant.")

    if any(p.search(answer) for p in _BLOCKED):
        return GuardrailResult(False, "The model output contained disallowed content and was blocked.")

    return GuardrailResult(True, warnings=warnings)        