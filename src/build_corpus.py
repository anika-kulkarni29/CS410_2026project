import argparse
import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from readability import flesch_kincaid_grade, flesch_reading_ease

SOURCE_RELIABILITY = {
    "CancerGov": 1.0,
    "NIDDK": 1.0,
    "NINDS": 1.0,
    "NHLBI": 1.0,
    "CDC": 1.0,
    "MPlusHealthTopics": 1.0,
    "GARD": 0.9,
    "GHR": 0.9,
    "NIHSeniorHealth": 0.8,
}

SOURCE_NAMES = {
    "CancerGov": "National Cancer Institute",
    "NIDDK": "NIH – Diabetes, Digestive & Kidney Diseases",
    "NINDS": "NIH – Neurological Disorders & Stroke",
    "NHLBI": "NIH – Heart, Lung & Blood Institute",
    "CDC": "Centers for Disease Control and Prevention",
    "MPlusHealthTopics": "MedlinePlus (NLM)",
    "GARD": "Genetic & Rare Diseases Info Center (NIH)",
    "GHR": "Genetics Home Reference (NLM)",
    "NIHSeniorHealth": "NIHSeniorHealth (archived)",
}

SKIP_DIRS = {"10_MPlus_ADAM_QA", "11_MPlusDrugs_QA", "12_MPlusHerbsSupplements_QA"}


def clean(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def readability_score(text: str) -> tuple[float, float]:
    """Return (normalised reading ease 0..1, Flesch-Kincaid grade)."""
    ease = flesch_reading_ease(text)
    grade = flesch_kincaid_grade(text)
    norm = min(max(ease, 0.0), 100.0) / 100.0
    return round(norm, 4), round(grade, 1)


def parse_file(path: Path):
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return
    source = root.get("source", "")
    url = root.get("url", "")
    focus = clean(root.findtext("Focus", ""))
    for pair in root.iter("QAPair"):
        q = pair.find("Question")
        answer = clean(pair.findtext("Answer", ""))
        if q is None or len(answer.split()) < 15:
            continue
        question = clean(q.text)
        ease, grade = readability_score(answer)
        yield {
            "id": q.get("qid"),
            "focus": focus,
            "title": question,
            "qtype": q.get("qtype", ""),
            "text": answer,
            "source": source,
            "source_name": SOURCE_NAMES.get(source, source),
            "url": url,
            "readability": ease,
            "fk_grade": grade,
            "reliability": SOURCE_RELIABILITY.get(source, 0.7),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medquad", required=True, help="path to the cloned MedQuAD repo")
    ap.add_argument("--out", default="data/corpus.jsonl")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n, seen = 0, set()
    counts = {}
    with out.open("w", encoding="utf-8") as f:
        for sub in sorted(Path(args.medquad).iterdir()):
            if not sub.is_dir() or sub.name in SKIP_DIRS:
                continue
            for xml_file in sorted(sub.glob("*.xml")):
                for doc in parse_file(xml_file):
                    if doc["id"] in seen:
                        continue
                    seen.add(doc["id"])
                    f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                    counts[doc["source"]] = counts.get(doc["source"], 0) + 1
                    n += 1
    print(f"Wrote {n} documents to {out}")
    for s, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {s:20s} {c}")


if __name__ == "__main__":
    main()
