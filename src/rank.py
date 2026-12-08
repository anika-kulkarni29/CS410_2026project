import pickle
import re
from pathlib import Path

from expand import expand_query, plain_terms
from index import BM25Index, TfidfIndex, load_corpus, tokenize

METHODS = {
    "tfidf": "M1 · TF-IDF (baseline)",
    "bm25": "M2 · BM25",
    "bm25_qe": "M3 · BM25 + query expansion",
    "healthlens": "M4 · HealthLens (BM25 + QE + readability + reliability)",
}

ALPHA, BETA, GAMMA = 0.7, 0.2, 0.1
RERANK_DEPTH = 50

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = ROOT / "data" / "corpus.jsonl"
CACHE = ROOT / "data" / "index.pkl"


class HealthLens:
    def __init__(self, corpus_path: Path = DEFAULT_CORPUS, use_cache: bool = True):
        corpus_path = Path(corpus_path)
        if use_cache and CACHE.exists() and CACHE.stat().st_mtime > corpus_path.stat().st_mtime:
            with CACHE.open("rb") as f:
                self.docs, self.bm25, self.tfidf = pickle.load(f)
        else:
            self.docs = load_corpus(corpus_path)
            self.bm25 = BM25Index(self.docs)
            self.tfidf = TfidfIndex(self.docs)
            if use_cache:
                with CACHE.open("wb") as f:
                    pickle.dump((self.docs, self.bm25, self.tfidf), f)

    # ------------------------------------------------------------------ search
    def search(self, query: str, method: str = "healthlens", k: int = 10,
               sources: list[str] | None = None,
               alpha: float = ALPHA, beta: float = BETA, gamma: float = GAMMA) -> list[dict]:
        if not query.strip():
            return []
        depth = max(k, RERANK_DEPTH) * (4 if sources else 1)
        expansions: list[str] = []

        if method == "tfidf":
            hits = self.tfidf.search(query, depth)
        elif method == "bm25":
            hits = self.bm25.search(plain_terms(query), depth)
        elif method in ("bm25_qe", "healthlens"):
            terms, expansions = expand_query(query)
            hits = self.bm25.search(terms, depth)
        else:
            raise ValueError(f"unknown method {method}")

        if sources:
            hits = [(i, s) for i, s in hits if self.docs[i]["source"] in sources]

        results = []
        if method == "healthlens":
            hits = hits[:RERANK_DEPTH]
            if hits:
                scores = [s for _, s in hits]
                lo, hi = min(scores), max(scores)
                for i, s in hits:
                    rel = (s - lo) / (hi - lo) if hi > lo else 1.0
                    d = self.docs[i]
                    final = alpha * rel + beta * d["readability"] + gamma * d["reliability"]
                    results.append(self._result(i, final, relevance=rel, expansions=expansions))
                results.sort(key=lambda r: -r["score"])
        else:
            results = [self._result(i, s, expansions=expansions) for i, s in hits]

        results = results[:k]
        for rank, r in enumerate(results, 1):
            r["rank"] = rank
            r["snippet"] = make_snippet(r["text"], query, expansions)
        return results

    def _result(self, i: int, score: float, relevance: float | None = None,
                expansions: list[str] | None = None) -> dict:
        d = dict(self.docs[i])
        d.update(doc_index=i, score=round(score, 4), relevance=relevance,
                 expansions=expansions or [])
        return d

    def quick_definition(self, query: str, results: list[dict]) -> dict | None:
        q = set(tokenize(query))
        for r in results:
            if r["qtype"] == "information" and set(tokenize(r["focus"])) <= q:
                return r
        for r in results:
            if r["qtype"] == "information" and set(tokenize(r["focus"])) & q:
                return r
        return None

    def related_topics(self, results: list[dict], exclude: str = "", n: int = 6) -> list[str]:
        seen, out = {exclude.lower()}, []
        for r in results:
            f = r["focus"]
            if f and f.lower() not in seen:
                seen.add(f.lower())
                out.append(f)
            if len(out) >= n:
                break
        return out


# ---------------------------------------------------------------- snippets
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def make_snippet(text: str, query: str, expansions: list[str] | None = None,
                 max_chars: int = 320) -> str:
    q_terms = set(tokenize(query))
    for p in expansions or []:
        q_terms |= set(tokenize(p))
    sents = _SENT_SPLIT.split(text)
    if not sents:
        return text[:max_chars]
    best = max(range(len(sents)), key=lambda j: (len(q_terms & set(tokenize(sents[j]))), -j))
    snippet = sents[best]
    j = best + 1
    while len(snippet) < 160 and j < len(sents):
        snippet += " " + sents[j]
        j += 1
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0] + "…"
    return snippet


def highlight(snippet: str, query: str, expansions: list[str] | None = None) -> str:
    q_terms = set(tokenize(query))
    for p in expansions or []:
        q_terms |= set(tokenize(p))

    def repl(m):
        w = m.group(0)
        toks = tokenize(w)
        return f"**{w}**" if toks and toks[0] in q_terms else w

    return re.sub(r"[A-Za-z0-9]+", repl, snippet)
