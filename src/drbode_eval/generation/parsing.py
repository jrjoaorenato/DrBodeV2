from __future__ import annotations

import re
import unicodedata

_NUMERIC_RE = re.compile(r"\d+\.?\d*")
_NEGATION_TERMS_PT = ("não", "sem", "ausência", "nem")


def parse_mcqa_answer(response: str, valid_choices: str = "ABCDE") -> str:
    """Extract the first valid multiple-choice letter from a response."""
    valid = set(valid_choices.upper())
    normalized = response.strip().upper()
    token_match = re.search(r"\b([A-Z])\b", normalized)
    if token_match and token_match.group(1) in valid:
        return token_match.group(1)
    for char in normalized:
        if char in valid:
            return char
    return ""


def normalize_text(text: object) -> str:
    """Normalize text for translation metrics and consistency checks."""
    if text is None:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", " ", normalized).strip()


def negation_consistent(reference: str, candidate: str) -> bool:
    """Return whether reference and candidate agree on simple negation markers."""
    reference_norm = normalize_text(reference)
    candidate_norm = normalize_text(candidate)
    ref_neg = any(term in reference_norm for term in _NEGATION_TERMS_PT)
    cand_neg = any(term in candidate_norm for term in _NEGATION_TERMS_PT)
    return ref_neg == cand_neg


def numeric_mismatch(reference: str, candidate: str) -> bool:
    """Return whether numeric tokens differ between reference and candidate."""
    return set(_NUMERIC_RE.findall(reference)) != set(_NUMERIC_RE.findall(candidate))
