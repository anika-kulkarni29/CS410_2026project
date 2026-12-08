import argparse
import csv
import random
from pathlib import Path

from rank import METHODS, HealthLens

ROOT = Path(__file__).resolve().parent.parent


def load_queries(path=ROOT / "data" / "queries.tsv"):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--out", default=str(ROOT / "data" / "judgments.csv"))
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} already exists.")

    engine = HealthLens()
    rng = random.Random(410)
    rows = []
    for q in load_queries():
        pooled = {}
        for m in METHODS:
            for r in engine.search(q["query"], method=m, k=args.depth):
                pooled[r["id"]] = r
        docs = list(pooled.values())
        rng.shuffle(docs)
        for r in docs:
            rows.append({
                "qid": q["qid"], "query": q["query"], "doc_id": r["id"],
                "relevance": "", "understandable": "",
                "title": r["title"], "source": r["source"],
                "text": r["text"][:1500], "url": r["url"],
            })
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} query-document pairs to judge -> {out}")


if __name__ == "__main__":
    main()
