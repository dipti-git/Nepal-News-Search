"""Step 1 - Data collection.

Downloads the latest 2,000 OnlineKhabar English articles through the public
WordPress REST API (100 per page, pages 1 to 20) and saves them as JSON lines.

    python fetch_data.py                 # latest 2,000 articles (20 pages)
    python fetch_data.py --pages 5       # latest 500 articles
    python fetch_data.py --out my.jsonl  # save somewhere else

Only needs the `requests` package. Each line of the output file is one article:
{"id", "date", "link", "title", "content"} with the content still in HTML.
Run `python build_index.py` afterwards to rebuild the search indexes.
"""
import argparse
import json
from pathlib import Path
import time

import requests

import config

HEADERS = {"User-Agent": "nepal-news-search/1.0 (student search project)"}


def fetch_page(session: requests.Session, page: int, retries: int = 4) -> list[dict]:
    params = {"per_page": config.PER_PAGE, "page": page, "_fields": config.API_FIELDS}
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(config.API_URL, params=params, headers=HEADERS, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as err:
            if attempt == retries:
                raise
            wait = 2 ** attempt
            print(f"  page {page}: {err} - retrying in {wait}s")
            time.sleep(wait)
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Download OnlineKhabar English articles.")
    parser.add_argument("--pages", type=int, default=config.N_PAGES, help="pages of 100 articles")
    parser.add_argument("--out", type=Path, default=config.RAW_PATH, help="output .jsonl file")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    articles: dict[int, dict] = {}

    with requests.Session() as session:
        for page in range(1, args.pages + 1):
            posts = fetch_page(session, page)
            for post in posts: # looping across 100 posts in a page
                # New posts published mid-download shift the pages, so the same
                # article can show up twice; keep one copy per id.
                articles.setdefault(
                    post["id"],
                    {
                        "id": post["id"],
                        "date": post["date"],
                        "link": post["link"],
                        "title": post["title"]["rendered"],
                        "content": post["content"]["rendered"],
                    },
                )
            print(f"page {page:>2}/{args.pages}: {len(posts)} posts ({len(articles)} unique so far)")
            time.sleep(0.5)  # be polite to the server

    ordered = sorted(articles.values(), key=lambda a: a["date"], reverse=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for article in ordered:
            f.write(json.dumps(article, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(ordered)} articles to {args.out}")
    print(f"Date range: {ordered[-1]['date'][:10]} to {ordered[0]['date'][:10]}")


if __name__ == "__main__":
    main()
