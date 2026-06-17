"""
fact_check.py
Fake-news / fact-checking module for FactShield AI.

Strategy (no paid API needed):
  1. Extract key entities/numbers from the statement.
  2. Search Wikipedia for the most relevant article.
  3. Compare statement tokens against the article summary.
  4. Score credibility via overlap, contradiction signals, and heuristics.
"""

import re
import math
import urllib.request
import urllib.parse
import urllib.error
import json


# ── helpers ──────────────────────────────────────────────────────────────────

def _tokenise(text: str) -> set:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    stopwords = {
        "the","a","an","is","are","was","were","be","been","being","have","has",
        "had","do","does","did","will","would","could","should","may","might",
        "shall","can","of","in","on","at","to","for","with","by","from","up",
        "and","but","or","nor","not","so","yet","both","either","neither","this",
        "that","these","those","it","its","he","she","they","we","i","you","who",
        "which","what","when","where","why","how","all","each","every","both",
        "few","more","most","other","some","such","than","too","very","just","as",
    }
    return {w for w in text.split() if w not in stopwords and len(w) > 2}


def _wikipedia_summary(query: str) -> str:
    """Fetch Wikipedia article summary for the best-matching search result."""
    try:
        # Search
        search_url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=search"
            f"&srsearch={urllib.parse.quote(query)}&format=json&srlimit=3"
        )
        req = urllib.request.Request(search_url, headers={"User-Agent": "FactShield/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read())
        results = data.get("query", {}).get("search", [])
        if not results:
            return ""
        page_title = results[0]["title"]

        # Extract
        extract_url = (
            "https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
            f"&exintro=1&explaintext=1&titles={urllib.parse.quote(page_title)}"
            "&format=json"
        )
        req2 = urllib.request.Request(extract_url, headers={"User-Agent": "FactShield/1.0"})
        with urllib.request.urlopen(req2, timeout=6) as resp2:
            data2 = json.loads(resp2.read())
        pages = data2.get("query", {}).get("pages", {})
        for page in pages.values():
            return page.get("extract", "")[:3000]
        return ""
    except Exception:
        return ""


def _score_overlap(stmt_tokens: set, source_text: str) -> float:
    """Jaccard-style overlap between statement tokens and source text."""
    if not source_text or not stmt_tokens:
        return 0.0
    source_tokens = _tokenise(source_text)
    if not source_tokens:
        return 0.0
    intersection = stmt_tokens & source_tokens
    return len(intersection) / len(stmt_tokens)


CONTRADICTION_PATTERNS = [
    (r"\b(\d{4})\b", r"\b(\d{4})\b"),   # year mismatch handled separately
]

MISINFORMATION_SIGNALS = [
    r"\bfake\b", r"\bhoax\b", r"\bsatire\b", r"\bdebunked\b",
    r"\bmisleading\b", r"\bfalse claim\b", r"\bmisinformation\b",
    r"\bconspiracy\b", r"\bunverified\b",
]

CREDIBILITY_SIGNALS = [
    r"\bwikipedia\b", r"\bofficial\b", r"\bconfirmed\b", r"\bverified\b",
    r"\bpeer.reviewed\b", r"\bscientific\b", r"\bresearch\b",
]


def _detect_number_mismatch(statement: str, source: str) -> bool:
    stmt_nums   = set(re.findall(r"\b\d{4}\b|\b\d{1,3}(?:,\d{3})+\b|\b\d+\.\d+\b", statement))
    source_nums = set(re.findall(r"\b\d{4}\b|\b\d{1,3}(?:,\d{3})+\b|\b\d+\.\d+\b", source))
    if not stmt_nums or not source_nums:
        return False
    overlap = stmt_nums & source_nums
    return len(overlap) == 0 and len(stmt_nums) > 0


# ── main API ─────────────────────────────────────────────────────────────────

def verify_news_statement(statement: str) -> dict:
    stmt_tokens = _tokenise(statement)
    sources_checked = []
    credibility_score = 50.0   # baseline

    # Wikipedia search
    wiki_text = _wikipedia_summary(statement)
    wiki_source = "Wikipedia"

    if wiki_text:
        overlap = _score_overlap(stmt_tokens, wiki_text)
        credibility_score += overlap * 45          # up to +45

        # Number / year mismatch penalty
        if _detect_number_mismatch(statement, wiki_text):
            credibility_score -= 25

        # Misinformation signals in wiki text
        wiki_lower = wiki_text.lower()
        mis_hits = sum(1 for p in MISINFORMATION_SIGNALS if re.search(p, wiki_lower))
        credibility_score -= mis_hits * 8

        cred_hits = sum(1 for p in CREDIBILITY_SIGNALS if re.search(p, wiki_lower))
        credibility_score += cred_hits * 3

        sources_checked.append({
            "source":  wiki_source,
            "overlap": round(overlap * 100, 1),
            "snippet": wiki_text[:300].strip() + "…",
        })
    else:
        # No Wikipedia result — mild penalty
        credibility_score -= 10
        sources_checked.append({"source": wiki_source, "overlap": 0, "snippet": "No article found."})

    # Statement-level heuristics
    stmt_lower = statement.lower()
    sensational = [
        "100%", "absolutely", "never before", "shocking", "breaking",
        "you won't believe", "secret", "they don't want you to know",
        "government hiding", "big pharma", "mind control",
    ]
    hits = sum(1 for w in sensational if w in stmt_lower)
    credibility_score -= hits * 6

    # Clamp
    credibility_score = max(1.0, min(99.0, credibility_score))

    if credibility_score >= 70:
        verdict = "Likely Credible"
        status  = "safe"
    elif credibility_score >= 45:
        verdict = "Uncertain — Verify Further"
        status  = "warning"
    else:
        verdict = "Possibly Fake / Misleading"
        status  = "danger"

    return {
        "verdict":           verdict,
        "credibility_score": round(credibility_score, 1),
        "status":            status,
        "sources_checked":   sources_checked,
        "statement":         statement,
    }
