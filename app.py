import re
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rank import ALPHA, BETA, GAMMA, METHODS, HealthLens, highlight  # noqa: E402
from build_corpus import SOURCE_NAMES  # noqa: E402

st.set_page_config(page_title="HealthLens", page_icon="🔎", layout="wide")

EXAMPLES = [
    "high blood pressure",
    "what is hba1c",
    "memory loss in older adults",
    "kidney stones treatment",
    "shortness of breath",
    "sugar in urine",
]


@st.cache_resource(show_spinner="Building the search index (first run only)…")
def get_engine():
    return HealthLens()


def clean_title(t: str) -> str:
    t = t.replace("What is (are)", "What is").replace(" ?", "?")
    t = re.sub(r"What I need to know about ", "", t)
    return t


def reading_badge(grade: float) -> str:
    if grade <= 8:
        return f"Easy read (grade {grade:.0f})"
    if grade <= 12:
        return f"Moderate (grade {grade:.0f})"
    return f"Technical (grade {grade:.0f})"


def set_query(q: str):
    st.session_state.query = q


def render_results(results, query, show_scores):
    if not results:
        st.info("No matching documents. Try different or simpler words.")
        return
    for r in results:
        with st.container(border=True):
            st.markdown(f"**{r['rank']}. {clean_title(r['title'])}**")
            st.caption(f"🏛️ {r['source_name']}  ·  {reading_badge(r['fk_grade'])}")
            st.markdown(highlight(r["snippet"], query, r["expansions"]))
            with st.expander("Read full answer"):
                st.write(r["text"])
                if r["url"]:
                    st.markdown(f"[Open original source ↗]({r['url']})")
            if show_scores:
                parts = f"final score {r['score']}"
                if r["relevance"] is not None:
                    parts += (f" = {ALPHA}·relevance {r['relevance']:.2f}"
                              f" + {BETA}·readability {r['readability']:.2f}"
                              f" + {GAMMA}·reliability {r['reliability']:.2f}")
                st.caption(parts)


engine = get_engine()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    method = st.selectbox("Ranking method", list(METHODS), index=3, format_func=METHODS.get)
    compare = st.toggle("Compare with baseline (M2 · BM25)", value=False)
    k = st.slider("Number of results", 3, 20, 8)
    available = sorted({d["source"] for d in engine.docs})
    sources = st.multiselect("Only show these sources", available,
                             format_func=lambda s: SOURCE_NAMES.get(s, s))
    show_scores = st.toggle("Show score breakdown", value=False)
    st.divider()
    st.caption(f"Collection: {len(engine.docs):,} documents from {len(available)} "
               "U.S. government health sources (NIH, CDC, NLM) via the MedQuAD dataset.")

# ------------------------------------------------------------------ header
st.title("🔎 HealthLens")
st.markdown("Understand medical terms and questions using **trusted, readable** health sources.")
st.warning("HealthLens provides general health information only. It does not diagnose "
           "conditions or replace advice from a healthcare professional.", icon="⚕️")

st.text_input("Enter a medical term or question", key="query",
              placeholder="e.g. what does high A1C mean?")
cols = st.columns(len(EXAMPLES))
for c, ex in zip(cols, EXAMPLES):
    c.button(ex, on_click=set_query, args=(ex,), use_container_width=True)

query = st.session_state.get("query", "").strip()
if not query:
    st.stop()

results = engine.search(query, method=method, k=k, sources=sources or None)

if results and results[0]["expansions"]:
    st.caption("Also searched for: " + ", ".join(f"*{e}*" for e in results[0]["expansions"]))

pool = engine.search(query, method=method, k=20, sources=sources or None)
definition = engine.quick_definition(query, pool)
if definition:
    first = " ".join(re.split(r"(?<=[.!?])\s+", definition["text"])[:2])
    st.info(f"**Quick definition – {definition['focus']}:** {first}\n\n"
            f"*Source: {definition['source_name']}*", icon="📘")
related = engine.related_topics(pool, exclude=definition["focus"] if definition else "")
if related:
    st.markdown("**Related topics:**")
    rcols = st.columns(len(related))
    for c, topic in zip(rcols, related):
        c.button(topic, key=f"rel-{topic}", on_click=set_query, args=(topic,),
                 use_container_width=True)

st.divider()
if compare:
    left, right = st.columns(2)
    with left:
        st.subheader(METHODS["bm25"])
        render_results(engine.search(query, method="bm25", k=k, sources=sources or None),
                       query, show_scores)
    with right:
        st.subheader(METHODS[method])
        render_results(results, query, show_scores)
else:
    st.subheader(f"Results · {METHODS[method]}")
    render_results(results, query, show_scores)
