import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from pool import load_queries
from rank import METHODS, HealthLens

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def load_judgments(path):
    rel, und = defaultdict(dict), defaultdict(dict)
    if not Path(path).exists():
        return rel, und
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["relevance"].strip() != "":
                rel[row["qid"]][row["doc_id"]] = int(float(row["relevance"]))
            if row["understandable"].strip() != "":
                und[row["qid"]][row["doc_id"]] = int(float(row["understandable"]))
    return rel, und


def dcg(gains):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg(ranked_gains, all_gains, k):
    ideal = dcg(sorted(all_gains, reverse=True)[:k])
    return dcg(ranked_gains[:k]) / ideal if ideal > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--judgments", default=str(ROOT / "data" / "judgments.csv"))
    args = ap.parse_args()
    k = args.k

    engine = HealthLens()
    queries = load_queries()
    rel, und = load_judgments(args.judgments)
    have_judgments = any(rel.values())
    if not have_judgments:
        print("No relevance judgments found yet - reporting readability only.\n"
              "Run `python src/pool.py`, fill in data/judgments.csv, then re-run.\n")

    per_query = []
    for q in queries:
        qid = q["qid"]
        for m in METHODS:
            res = engine.search(q["query"], method=m, k=k)
            ids = [r["id"] for r in res]
            gains = [rel[qid].get(d, 0) for d in ids]
            row = {
                "qid": qid, "query": q["query"], "method": m,
                "FK grade": sum(r["fk_grade"] for r in res) / len(res) if res else float("nan"),
                "unjudged": sum(d not in rel[qid] for d in ids),
            }
            if have_judgments:
                row["P@k"] = sum(g >= 1 for g in gains) / k
                row["nDCG@k"] = ndcg(gains, list(rel[qid].values()), k)
                judged_u = [und[qid][d] for d in ids if d in und[qid]]
                row["Und@k"] = sum(judged_u) / len(judged_u) if judged_u else float("nan")
            per_query.append(row)

    df = pd.DataFrame(per_query)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "per_query.csv", index=False)

    cols = [c for c in ["P@k", "nDCG@k", "Und@k", "FK grade", "unjudged"] if c in df]
    summary = df.groupby("method", sort=False)[cols].mean().round(3)
    summary.index = [METHODS[m] for m in summary.index]
    summary.columns = [c.replace("@k", f"@{k}") for c in summary.columns]
    summary.to_csv(RESULTS / "metrics.csv")
    (RESULTS / "metrics.md").write_text(summary.to_markdown(), encoding="utf-8")
    print(summary.to_string())

    # chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    short = ["M1 TF-IDF", "M2 BM25", "M3 BM25+QE", "M4 HealthLens"]
    color = ["#9aa5b1", "#7b8794", "#3e7cb1", "#1f9d74"]
    panels = [c for c in summary.columns if c != "unjudged"]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.6))
    axes = [axes] if len(panels) == 1 else axes
    for ax, col in zip(axes, panels):
        vals = summary[col].values
        ax.bar(short, vals, color=color)
        ax.set_title(col + (" (lower = easier)" if "FK" in col else ""), fontsize=11)
        ax.tick_params(axis="x", labelrotation=30, labelsize=9)
        for x, v in enumerate(vals):
            ax.text(x, v, f"{v:.2f}" if v < 5 else f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        if "FK" not in col:
            ax.set_ylim(0, 1.05)
    fig.suptitle(f"HealthLens evaluation · {len(queries)} queries · top {k}", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "metrics.png", dpi=160)
    print(f"\nSaved results/metrics.csv, results/metrics.md, results/per_query.csv, results/metrics.png")


if __name__ == "__main__":
    main()
