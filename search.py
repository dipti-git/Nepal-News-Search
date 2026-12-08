"""Step 4 - Retrieval and ranking.

One engine, three methods, all returning the top articles with a snippet:

* keyword  - BM25 over stemmed tokens
* semantic - cosine similarity between the query embedding and passage
             embeddings in ChromaDB; an article scores as its best passage
* hybrid   - reciprocal rank fusion (RRF) of the two rankings above

    python search.py "earthquake relief" --method hybrid
"""
import argparse
import json
import pickle

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

import config
import preprocess


class SearchEngine:
    def __init__(self) -> None:
        for path in (config.CLEAN_PATH, config.BM25_PATH, config.CHROMA_DIR):
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} is missing - run `python fetch_data.py` and `python build_index.py`."
                )
        with open(config.CLEAN_PATH, encoding="utf-8") as f:
            self.articles = {a["id"]: a for a in map(json.loads, f)}
        with open(config.BM25_PATH, "rb") as f:
            saved = pickle.load(f)
        self.bm25, self.bm25_ids = saved["bm25"], saved["ids"]
        self.collection = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection(
            config.CHROMA_COLLECTION
        )
        self.model = SentenceTransformer(config.EMBEDDING_MODEL)

    # --- rankers: each returns [(article_id, score, best_passage_or_None)] ----
    def _rank_keyword(self, query: str, n: int) -> list[tuple[int, float, str | None]]:
        tokens = preprocess.tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = np.argsort(scores)[::-1][:n]
        return [(self.bm25_ids[i], float(scores[i]), None) for i in order if scores[i] > 0]

    def _rank_semantic(self, query: str, n: int) -> list[tuple[int, float, str | None]]:
        embedding = self.model.encode([query], normalize_embeddings=True)
        hits = self.collection.query(
            query_embeddings=embedding.tolist(),
            n_results=min(config.DENSE_PASSAGES, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        best: dict[int, tuple[int, float, str]] = {}
        for doc, meta, dist in zip(hits["documents"][0], hits["metadatas"][0], hits["distances"][0]):
            article_id = meta["article_id"]
            if article_id not in best:  # passages arrive best-first
                best[article_id] = (article_id, 1.0 - dist, doc)  # cosine similarity
        return list(best.values())[:n]

    # --- public API --------------------------------------------------------------
    def search(self, query: str, method: str = "hybrid", k: int = config.TOP_K) -> list[dict]:
        query = query.strip()
        if not query:
            return []
        if method == "keyword":
            ranked = [(i, s, p, {}) for i, s, p in self._rank_keyword(query, k)]
        elif method == "semantic":
            ranked = [(i, s, p, {}) for i, s, p in self._rank_semantic(query, k)]
        elif method == "hybrid":
            ranked = self._fuse(query, k)
        else:
            raise ValueError(f"unknown method: {method}")

        stems = set(preprocess.tokenize(query))
        results = []
        for rank, (article_id, score, passage, detail) in enumerate(ranked, start=1):
            article = self.articles[article_id]
            results.append(
                {
                    "rank": rank,
                    "id": article_id,
                    "title": article["title"],
                    "link": article["link"],
                    "date": article["date"][:10],
                    "score": score,
                    "snippet": make_snippet(passage or article["text"], stems) or article["title"],
                    **detail,
                }
            )
        return results

    def _fuse(self, query: str, k: int) -> list[tuple[int, float, str | None, dict]]:
        """Reciprocal rank fusion: score(d) = sum over rankers of 1 / (RRF_K + rank).

        BM25 scores and cosine similarities live on different scales, so they
        cannot simply be added. RRF only uses each ranker's *ranks*, which
        need no normalisation; an article ranked well by both rises to the top.
        """
        keyword = self._rank_keyword(query, config.CANDIDATES)
        semantic = self._rank_semantic(query, config.CANDIDATES)
        fused: dict[int, dict] = {}
        for name, ranking in (("keyword_rank", keyword), ("semantic_rank", semantic)):
            for rank, (article_id, _, passage) in enumerate(ranking, start=1):
                entry = fused.setdefault(article_id, {"score": 0.0, "passage": None, "detail": {}})
                entry["score"] += 1.0 / (config.RRF_K + rank)
                entry["detail"][name] = rank
                entry["passage"] = entry["passage"] or passage
        ordered = sorted(fused.items(), key=lambda item: item[1]["score"], reverse=True)[:k]
        return [(i, e["score"], e["passage"], e["detail"]) for i, e in ordered]


def make_snippet(text: str, query_stems: set[str], max_chars: int = 320) -> str:
    """Pick the run of sentences that covers the most distinct query terms."""
    sentences = preprocess.split_sentences(text.replace("\n", " "))
    if not sentences:
        return ""
    overlap = [len(query_stems & set(preprocess.tokenize(s))) for s in sentences]
    best = max(range(len(sentences)), key=lambda i: (overlap[i], -i))  # ties: earliest
    snippet, i = sentences[best], best + 1
    while i < len(sentences) and len(snippet) + len(sentences[i]) < max_chars:
        snippet += " " + sentences[i]
        i += 1
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0] + " ..."
    return ("... " if best > 0 else "") + snippet


def main() -> None:
    parser = argparse.ArgumentParser(description="Search OnlineKhabar English articles.")
    parser.add_argument("query")
    parser.add_argument("--method", choices=list(config.METHODS), default="hybrid")
    parser.add_argument("-k", type=int, default=config.TOP_K)
    args = parser.parse_args()

    engine = SearchEngine()
    print(f"\n{config.METHODS[args.method]} results for: {args.query!r}\n")
    for r in engine.search(args.query, args.method, args.k):
        print(f"{r['rank']:>2}. [{r['score']:.4f}] {r['title']} ({r['date']})")
        print(f"    {r['link']}\n    {r['snippet']}\n")


if __name__ == "__main__":
    main()
