"""Step 5 - Evaluation.

For each of the 10 test queries, every method returns its top 5 articles.
Each (query, article) pair is marked relevant (1) or not (0) in
eval/judgments.json, and precision@5 = relevant results in the top 5 / 5.

    python evaluate.py            # print the table and write eval/results.md
    python evaluate.py --pool     # list the pairs that still need a judgment

Judgments can also be made in the "Evaluation" tab of the Streamlit app.
"""
import argparse
import json

import config
from search import SearchEngine


def load_queries() -> list[str]:
    with open(config.QUERIES_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_judgments() -> dict[str, dict[str, int]]:
    if not config.JUDGMENTS_PATH.exists():
        return {}
    with open(config.JUDGMENTS_PATH, encoding="utf-8") as f:
        return json.load(f)


def save_judgments(judgments: dict[str, dict[str, int]]) -> None:
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.JUDGMENTS_PATH, "w", encoding="utf-8") as f:
        json.dump(judgments, f, indent=2, ensure_ascii=False)


def run_all(engine: SearchEngine, queries: list[str]) -> dict[str, dict[str, list[dict]]]:
    """{query: {method: top-5 results}}"""
    return {
        q: {m: engine.search(q, m, config.EVAL_K) for m in config.METHODS} for q in queries
    }


def pool(runs: dict[str, dict[str, list[dict]]]) -> dict[str, list[dict]]:
    """Unique articles per query across all methods, ordered by article id so the
    order does not reveal which method returned an article or at what rank."""
    pooled = {}
    for query, by_method in runs.items():
        seen = {r["id"]: r for results in by_method.values() for r in results}
        pooled[query] = [seen[i] for i in sorted(seen)]
    return pooled


def score(runs: dict, judgments: dict) -> tuple[list[dict], dict[str, float], int]:
    """Per-query precision@5 rows, the mean per method, and the unjudged count.

    An unjudged result counts as not relevant, so missing judgments can only
    lower a score, never inflate it.
    """
    rows, missing = [], 0
    for query, by_method in runs.items():
        row = {"query": query}
        judged = judgments.get(query, {})
        for method, results in by_method.items():
            missing += sum(1 for r in results if str(r["id"]) not in judged)
            relevant = sum(judged.get(str(r["id"]), 0) for r in results)
            row[method] = relevant / config.EVAL_K
        rows.append(row)
    means = {m: sum(r[m] for r in rows) / len(rows) for m in config.METHODS} if rows else {}
    return rows, means, missing


def to_markdown(rows: list[dict], means: dict[str, float]) -> str:
    header = "| Query | " + " | ".join(config.METHODS.values()) + " |"
    lines = [header, "|---|" + "---:|" * len(config.METHODS)]
    for row in rows:
        lines.append(f"| {row['query']} | " + " | ".join(f"{row[m]:.2f}" for m in config.METHODS) + " |")
    lines.append("| **Mean precision@5** | " + " | ".join(f"**{means[m]:.2f}**" for m in config.METHODS) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Precision@5 for the three search methods.")
    parser.add_argument("--pool", action="store_true", help="print results that still need a judgment")
    args = parser.parse_args()

    engine = SearchEngine()
    runs = run_all(engine, load_queries())
    judgments = load_judgments()

    if args.pool:
        for query, results in pool(runs).items():
            todo = [r for r in results if str(r["id"]) not in judgments.get(query, {})]
            if todo:
                print(f"\n## {query}")
                for r in todo:
                    print(f"- {r['id']} | {r['title']} ({r['date']})\n    {r['snippet']}")
        return

    rows, means, missing = score(runs, judgments)
    table = to_markdown(rows, means)
    print("\n" + table + "\n")
    if missing:
        print(f"WARNING: {missing} results have no judgment yet and were counted as not relevant.")
    else:
        config.RESULTS_PATH.write_text(table + "\n", encoding="utf-8")
        print(f"Saved to {config.RESULTS_PATH}")


if __name__ == "__main__":
    main()
