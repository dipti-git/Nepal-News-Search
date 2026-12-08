"""Step 6 - Interface.

    streamlit run app.py
"""
import html
import re

import pandas as pd
import streamlit as st

import config
import evaluate
import preprocess
from search import SearchEngine

st.set_page_config(page_title="Nepal News Search", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading the search indexes ...")
def get_engine() -> SearchEngine:
    return SearchEngine()


@st.cache_data(show_spinner="Running the test queries ...")
def eval_runs(queries: tuple[str, ...]) -> dict:
    return evaluate.run_all(get_engine(), list(queries))


def highlight(snippet: str, query: str) -> str:
    """Escape the snippet and wrap words that match a query term in <mark>."""
    stems = set(preprocess.tokenize(query))

    def mark(match: re.Match) -> str:
        word = match.group(0)
        return f"<mark>{word}</mark>" if set(preprocess.tokenize(word)) & stems else word

    return re.sub(r"[A-Za-z0-9]+", mark, html.escape(snippet, quote=False))


def show_results(results: list[dict], query: str, method: str) -> None:
    if not results:
        st.info("No results. Keyword search needs at least one query word to appear in an article.")
        return
    for r in results:
        st.markdown(f"**{r['rank']}. [{html.escape(r['title'])}]({r['link']})**")
        if method == "keyword":
            detail = f"BM25 score {r['score']:.2f}"
        elif method == "semantic":
            detail = f"cosine similarity {r['score']:.3f}"
        else:
            kw, sem = r.get("keyword_rank"), r.get("semantic_rank")
            detail = (
                f"RRF score {r['score']:.4f} · keyword rank {kw if kw else '–'}"
                f" · semantic rank {sem if sem else '–'}"
            )
        st.caption(f"{r['date']} · {detail}")
        st.markdown(
            f"<div style='margin:-0.6rem 0 1.1rem 0'>{highlight(r['snippet'], query)}</div>",
            unsafe_allow_html=True,
        )


try:
    engine = get_engine()
except FileNotFoundError as err:
    st.error(str(err))
    st.stop()

st.title("🔎 Nepal News Search")
dates = sorted(a["date"][:10] for a in engine.articles.values())
st.caption(
    f"{len(engine.articles):,} OnlineKhabar English articles, {dates[0]} to {dates[-1]} · "
    "keyword, semantic and hybrid search"
)

search_tab, eval_tab, about_tab = st.tabs(["Search", "Evaluation", "How it works"])

# --- Search ---------------------------------------------------------------------
with search_tab:
    with st.form("search"):
        query = st.text_input("Search query", placeholder="e.g. landslide blocks highway")
        left, right = st.columns([3, 1])
        choice = left.radio(
            "Method",
            ["compare", "hybrid", "keyword", "semantic"],
            format_func=lambda m: config.METHODS.get(m, "Compare all three"),
            horizontal=True,
        )
        k = right.slider("Results", 5, 20, config.TOP_K)
        st.form_submit_button("Search", type="primary")

    if query.strip():
        if choice == "compare":
            for column, method in zip(st.columns(3), config.METHODS):
                with column:
                    st.subheader(config.METHODS[method])
                    show_results(engine.search(query, method, k), query, method)
        else:
            show_results(engine.search(query, choice, k), query, choice)

# --- Evaluation -----------------------------------------------------------------
with eval_tab:
    st.markdown(
        f"Each method returns its top {config.EVAL_K} articles for {len(evaluate.load_queries())} test "
        f"queries. Every result is marked relevant or not, and **precision@{config.EVAL_K}** is the "
        f"share of a method's top {config.EVAL_K} that is relevant."
    )
    queries = evaluate.load_queries()
    runs = eval_runs(tuple(queries))
    judgments = evaluate.load_judgments()
    rows, means, missing = evaluate.score(runs, judgments)

    table = pd.DataFrame(rows).set_index("query").rename(columns=config.METHODS)
    table.loc[f"Mean precision@{config.EVAL_K}"] = [means[m] for m in config.METHODS]
    # Explicit text colour: the highlight must stay readable in the dark theme too.
    best = "background-color: #1e7e34; color: #ffffff; font-weight: 600"
    st.dataframe(
        table.style.format("{:.2f}").highlight_max(axis=1, props=best),
        width="stretch",
        height=(len(table) + 1) * 35 + 3,  # tall enough to show the mean row without scrolling
    )
    st.caption("Green marks the best method for each query (ties are all marked).")
    if missing:
        st.warning(f"{missing} results have no judgment yet; they count as not relevant until marked.")

    st.subheader(f"Mark the top {config.EVAL_K} results")
    st.caption(
        f"Pick a query and a method to see exactly the {config.EVAL_K} results that method is scored on. "
        "A judgment belongs to the article, so an article returned by two methods is marked once."
    )
    left, right = st.columns([2, 3])
    selected = left.selectbox("Test query", queries)
    method = right.radio("Method", list(config.METHODS), format_func=config.METHODS.get, horizontal=True)
    with st.form("judge"):
        marks = {}
        for r in runs[selected][method][: config.EVAL_K]:
            saved = judgments.get(selected, {}).get(str(r["id"]))
            marks[str(r["id"])] = st.checkbox(
                f"**{r['rank']}. {r['title']}** ({r['date']})"
                + ("" if saved is not None else " · *not yet judged*"),
                value=bool(saved),
                key=f"judge|{selected}|{method}|{r['id']}",
            )
            st.caption(f"{r['snippet']} [open]({r['link']})")
        if st.form_submit_button("Save judgments (ticked = relevant)", type="primary"):
            judgments.setdefault(selected, {}).update({i: int(v) for i, v in marks.items()})
            evaluate.save_judgments(judgments)
            # Forget every tick box so the same article under another method
            # reloads its saved judgment instead of showing a stale tick.
            for key in [k for k in st.session_state if str(k).startswith("judge|")]:
                del st.session_state[key]
            st.rerun()

# --- How it works -----------------------------------------------------------------
with about_tab:
    st.markdown(
        f"""
**Keyword (BM25).** Titles and bodies are lowercased, stop words are removed and words are
stemmed. BM25 then scores an article by how often the query terms appear in it, favouring rare
terms and correcting for article length. It only finds articles that contain the query's words.

**Semantic (embeddings).** Each article is split into passages of about {config.CHUNK_WORDS} words,
left as written. `{config.EMBEDDING_MODEL.split('/')[-1]}` turns every passage into a vector, stored
in a ChromaDB vector database ({engine.collection.count():,} passages). The query is embedded the
same way and an article scores as its closest passage, so it can match on meaning without sharing
any words.

**Hybrid (reciprocal rank fusion).** BM25 scores and cosine similarities are on different scales,
so they are not added. Each method ranks its top {config.CANDIDATES} articles and an article's
fused score is the sum of `1 / ({config.RRF_K} + rank)` over the two lists. Articles that both
methods rank highly come first.
"""
    )
