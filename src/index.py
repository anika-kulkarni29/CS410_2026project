import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from nltk.stem import PorterStemmer

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not now of off on once only or other our ours ourselves out over own same she
should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where
which while who whom why will with would you your yours yourself yourselves
get gets mean means meaning tell know
""".split())

_TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = PorterStemmer()
_stem_cache: dict[str, str] = {}


def stem(word: str) -> str:
    s = _stem_cache.get(word)
    if s is None:
        s = _stemmer.stem(word)
        _stem_cache[word] = s
    return s


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def load_corpus(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def doc_fields(doc: dict) -> str:
    head = f"{doc['focus']} {doc['title']}"
    return f"{head} {head} {doc['text']}"


class BM25Index:
    def __init__(self, docs: list[dict], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        for i, doc in enumerate(docs):
            tokens = tokenize(doc_fields(doc))
            self.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))
        self.N = len(docs)
        self.avgdl = sum(self.doc_len) / max(1, self.N)
        self.idf = {
            t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def score(self, weighted_terms: dict[str, float]) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        k1, b, avgdl = self.k1, self.b, self.avgdl
        for term, w in weighted_terms.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_id, tf in self.postings[term]:
                dl = self.doc_len[doc_id]
                scores[doc_id] += w * idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
        return scores

    def search(self, weighted_terms: dict[str, float], k: int = 50) -> list[tuple[int, float]]:
        scores = self.score(weighted_terms)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


class TfidfIndex:
    def __init__(self, docs: list[dict]):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(doc_fields(d) for d in docs)

    def search(self, query: str, k: int = 50) -> list[tuple[int, float]]:
        q = self.vectorizer.transform([query])
        sims = (self.matrix @ q.T).toarray().ravel()
        top = sims.argsort()[::-1][:k]
        return [(int(i), float(sims[i])) for i in top if sims[i] > 0]
