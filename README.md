# Nepal News Search

**Question:** which search method finds the most relevant Nepali news: keyword, semantic or hybrid?

The project downloads the latest 2,000 [OnlineKhabar English](https://english.onlinekhabar.com/)
articles, indexes them three ways, compares the methods on 10 test queries, and serves a search
box in Streamlit.

## Flowchart

The top box runs once to build the indexes. The second box runs on every search. Dotted arrows
show a search reading an index.

```mermaid
flowchart TD
    subgraph BUILD["Build once: fetch_data.py and build_index.py"]
        direction TB
        API["OnlineKhabar WordPress API<br/>20 pages x 100 articles"]
        RAW[("data/articles_raw.jsonl<br/>2,000 articles in HTML")]
        CLEAN["Strip HTML<br/>preprocess.clean_article"]
        ART[("data/articles.jsonl<br/>plain text")]
        TOK["Lowercase, remove stop words, stem<br/>preprocess.bm25_tokens"]
        CHUNK["Split into passages of about 160 words<br/>preprocess.chunk_article"]
        EMB["Embed each passage<br/>multi-qa-MiniLM-L6-cos-v1"]
        BM25[("BM25 index<br/>16,844 terms")]
        VDB[("ChromaDB vector database<br/>6,758 passages")]

        API -->|"1. Data collection"| RAW
        RAW -->|"2. Text preparation"| CLEAN --> ART
        ART --> TOK -->|"3. Indexing (sparse)"| BM25
        ART --> CHUNK --> EMB -->|"3. Indexing (dense)"| VDB
    end

    subgraph SEARCH["Every search: search.py"]
        direction TB
        Q(["User query"])
        QTOK["Tokenise the query<br/>same steps as the articles"]
        QEMB["Embed the query<br/>same model as the passages"]
        KW["Keyword ranking<br/>BM25 score per article"]
        NEAR["200 nearest passages<br/>cosine similarity"]
        SEM["Semantic ranking<br/>article scores as its best passage"]
        RRF["Hybrid ranking<br/>reciprocal rank fusion of the top 50 from each<br/>1/(60 + keyword rank) + 1/(60 + semantic rank)"]
        SNIP["Top results with snippets"]

        Q --> QTOK --> KW
        Q --> QEMB --> NEAR --> SEM
        KW --> RRF
        SEM --> RRF
        KW --> SNIP
        SEM --> SNIP
        RRF -->|"4. Retrieval and ranking"| SNIP
    end

    BM25 -.-> KW
    VDB -.-> NEAR

    SNIP -->|"top 10"| APP["6. Interface: app.py<br/>Streamlit search box, three methods side by side"]
    SNIP -->|"top 5 for 10 test queries"| JUDGE["Mark each result relevant or not<br/>eval/judgments.json"]
    JUDGE --> P5["5. Evaluation: evaluate.py<br/>precision@5 per method"]
```

## System architecture

The flowchart above shows the order of the steps. This diagram shows the major components.
Everything runs on one machine.

```mermaid
flowchart LR
    API["OnlineKhabar<br/>news API"]
    INGEST["Data ingestion<br/>download and clean articles"]
    MODEL["Embedding model"]

    subgraph INDEX["Indexes"]
        BM25[("Keyword index<br/>BM25")]
        VDB[("Vector database<br/>ChromaDB")]
    end

    ENGINE["Search engine<br/>keyword, semantic, hybrid"]
    UI["Web interface<br/>Streamlit"]
    EVAL["Evaluation<br/>precision@5"]
    USER(["User"])

    API --> INGEST
    INGEST --> BM25
    INGEST --> MODEL --> VDB
    BM25 --> ENGINE
    VDB --> ENGINE
    MODEL -.->|embeds the query| ENGINE
    ENGINE --> UI
    ENGINE --> EVAL
    USER <-->|query and results| UI
```

| Component | Role |
|---|---|
| News API | Source of the 2,000 articles |
| Data ingestion | Downloads the articles and strips the HTML |
| Embedding model | Turns passages and queries into vectors |
| Indexes | BM25 for keyword search, ChromaDB for semantic search |
| Search engine | Ranks articles by keyword, semantic or hybrid (rank fusion) |
| Web interface | Search box that shows the results |
| Evaluation | Scores each method with precision@5 on the test queries |

## Set up the virtual environment

Needs Python 3.10 or newer. From this folder:

```bash
python3 -m venv .venv              # create the environment in .venv/
source .venv/bin/activate          # activate it (Linux, macOS)
# .venv\Scripts\activate           # activate it (Windows)
pip install --upgrade pip
pip install -r requirements.txt    # large download: includes PyTorch
```

Activate the environment again in every new terminal before running the scripts. `deactivate`
leaves it.

## Run it

```bash
python fetch_data.py      # 1. download 2,000 articles through the API
python build_index.py     # 2-3. clean the text, build the BM25 and vector indexes
python evaluate.py        # 5. precision@5 for the three methods
streamlit run app.py      # 6. search box at http://localhost:8501
```

A single query from the terminal: `python search.py "landslide blocks highway" --method hybrid`

## What has been done

1. **Environment.** Created `.venv` and installed `requirements.txt`.
2. **Data collection.** `fetch_data.py` downloaded 2,000 articles (14 October to 6 December
   2026) to `data/articles_raw.jsonl`.
3. **Text preparation.** `build_index.py` stripped the HTML and wrote `data/articles.jsonl`;
   none of the 2,000 articles came out empty.
4. **Indexing.** Built a BM25 index (16,844 distinct terms) and a ChromaDB vector database
   (6,758 passages, 384 dimensions).
5. **Retrieval and ranking.** `search.py` returns the top 10 with snippets for keyword,
   semantic and hybrid (reciprocal rank fusion) search.
6. **Evaluation.** Ran 10 test queries, judged the top 5 of each method, and computed
   precision@5 (results below).
7. **Interface.** `app.py` is the Streamlit search page.

The cleaned articles (`data/articles.jsonl`) are kept in the repository. The raw download
(`data/articles_raw.jsonl`) and `index/` are git-ignored because the two scripts rebuild them.

## Scraping the data yourself

```bash
python fetch_data.py                 # latest 2,000 articles (20 pages of 100)
python fetch_data.py --pages 5       # latest 500 only
python fetch_data.py --out my.jsonl  # write to another file
python build_index.py                # then rebuild the indexes
```

The script needs only `requests`, waits half a second between pages and retries failed pages.
A fresh pull brings in newer articles, so the saved judgments in `eval/judgments.json` will no
longer cover every result; unjudged results count as not relevant until you mark them.

## Files

| File | Step | What it does |
|---|---|---|
| `fetch_data.py` | 1. Data collection | Calls the WordPress REST API, 100 posts per page, pages 1 to 20 |
| `preprocess.py` | 2. Text preparation | HTML stripping, BM25 tokens, passages for the embedding model |
| `build_index.py` | 3. Indexing | BM25 index and ChromaDB vector database |
| `search.py` | 4. Retrieval and ranking | Keyword, semantic and hybrid search with snippets |
| `evaluate.py` | 5. Evaluation | Precision@5 over the 10 test queries |
| `app.py` | 6. Interface | Streamlit search box, method comparison, judging page |
| `config.py` | | All paths and settings in one place |
| `walkthrough.ipynb` | All | Notebook that explains each step and runs the functions |

## 1. Data collection

`https://english.onlinekhabar.com/wp-json/wp/v2/posts?per_page=100&page=N&_fields=id,date,link,title,content`
for `N` = 1 to 20. Articles are de-duplicated by id (a post published mid-download shifts the
pages) and saved to `data/articles_raw.jsonl`.

## 2. Text preparation

HTML is stripped for every method (BeautifulSoup; images, captions and embeds are dropped).
After that the two families get different text:

- **BM25** matches exact tokens, so text is lowercased, stop words are removed and words are
  stemmed (Porter), so that "elections" matches "election". The title is counted three times.
- **Embeddings** get the original sentences, because the model was trained on natural text.
  Articles are split at paragraph boundaries into passages of about 160 words, each prefixed with
  the article title. The model reads only a few hundred tokens, so embedding a whole article
  would ignore most of it.

## 3. Indexing

Both a sparse and a dense index are built, because the question is a comparison.

- **Sparse:** BM25 (`rank_bm25`). Chosen over plain TF-IDF because it damps repeated terms and
  corrects for article length, which matters when a 150-word brief competes with a long feature.
- **Dense:** `multi-qa-MiniLM-L6-cos-v1` from Sentence Transformers, a free 384-dimension model
  trained on question and passage pairs, which fits short queries against longer passages. It
  runs on a CPU. The vectors are stored in **ChromaDB**, a local vector database, with cosine
  similarity.
- **Hybrid** has no index of its own; it combines the two rankings at query time.

## 4. Retrieval and ranking

Every method returns the top 10 articles with a snippet: the sentences that cover the most query
terms, taken from the best-matching passage for semantic hits.

- **Keyword:** BM25 score of the article.
- **Semantic:** the 200 nearest passages are fetched and grouped by article; an article scores
  as its best passage.
- **Hybrid:** reciprocal rank fusion. BM25 scores and cosine similarities are on different
  scales, so adding them would need arbitrary normalisation. RRF uses only ranks: each method
  ranks its top 50 articles, and

  `score(article) = 1 / (60 + keyword rank) + 1 / (60 + semantic rank)`

  An article missing from one list gets nothing from it. Articles that both methods rank
  highly come first; 60 is the constant from the original RRF paper.

## 5. Evaluation

The 10 test queries are in `eval/queries.json`. They mix exact-wording queries ("gold price",
a person's name) with paraphrases whose words may not appear in the article ("protecting
endangered animals"). For each query the top 5 of every method were pooled and each article
marked relevant (1) or not (0) in `eval/judgments.json`. Precision@5 is the share of a method's
top 5 that is relevant.

| Query | Keyword (BM25) | Semantic (embeddings) | Hybrid (RRF) |
|---|---:|---:|---:|
| gold price | 1.00 | 1.00 | 1.00 |
| stock market performance | 0.60 | 1.00 | 1.00 |
| Nepal Premier League cricket | 1.00 | 0.80 | 0.80 |
| Prime Minister's visit to India | 1.00 | 1.00 | 1.00 |
| help for flood victims | 0.80 | 0.60 | 0.40 |
| protecting endangered animals | 0.20 | 0.60 | 0.40 |
| people killed in road accidents | 1.00 | 1.00 | 1.00 |
| Dan Bahadur Karki IGP reinstatement | 1.00 | 1.00 | 1.00 |
| drug smuggling arrests | 0.80 | 0.80 | 0.80 |
| Nepalis going abroad for work or study | 0.20 | 0.40 | 0.40 |
| **Mean precision@5** | **0.76** | **0.82** | **0.78** |

**Finding.** Semantic search scored highest (41 of 50 results relevant), then hybrid (39) and
keyword (38). The gap is small: three results separate best from worst.

- All three methods are perfect or near perfect when the query uses the article's own words
  (gold price, the India visit, road accidents, the IGP case).
- Semantic search wins on paraphrases. For "stock market performance" BM25 returned an article
  about LPG *stock* at customs; for "protecting endangered animals" it matched the word "animals"
  in articles about livestock transport and seized liquor.
- Keyword search wins when exact terms matter. For "help for flood victims" it found the
  donation and relief stories, while semantic search drifted to general flood coverage.
- Hybrid did not beat both. Rank fusion rewards articles that both methods agree on, so it also
  inherits each method's mistakes; on two queries it scored below the better single method.

**Limits.** Ten queries and 50 results per method is a small sample, and the judgments were made
by one judge from titles and snippets, with several borderline calls (for example, whether an
article about flood damage counts as "help for flood victims"). Treat the ranking as indicative,
not conclusive. To re-judge, edit `eval/judgments.json` or use the Evaluation tab in the app,
then run `python evaluate.py`.

## 6. Interface

`streamlit run app.py` opens three tabs: **Search** (query box; all three methods side
by side by default, or pick a single one), **Evaluation** (the precision table and a form to mark each method's top 5), and **How it works**.

## References

- DeepLearning.AI, *Large Language Models with Semantic Search*:
  <https://www.deeplearning.ai/short-courses/large-language-models-semantic-search/>.
  Source of the overall design: keyword search, dense retrieval, and combining them.
- Abhishek Thakur, BM25, hybrid search and rank fusion:
  <https://github.com/abhishekkrthakur/search>. Source of the BM25 plus reciprocal rank fusion
  approach.
- Sentence Transformers, semantic search with embeddings:
  <https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html>.
  Source of the model choice (the `multi-qa` models for query to passage search) and of
  normalised embeddings with cosine similarity.
