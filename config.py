"""Shared settings for the Nepal News Search project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "index"
EVAL_DIR = ROOT / "eval"

# --- 1. Data collection -----------------------------------------------------
API_URL = "https://english.onlinekhabar.com/wp-json/wp/v2/posts"
API_FIELDS = "id,date,link,title,content"
PER_PAGE = 100
N_PAGES = 20  # 20 pages x 100 = the latest 2,000 articles

RAW_PATH = DATA_DIR / "articles_raw.jsonl"   # as returned by the API (HTML)
CLEAN_PATH = DATA_DIR / "articles.jsonl"     # HTML stripped, one article per line

# --- 2/3. Text preparation and indexing --------------------------------------
BM25_PATH = INDEX_DIR / "bm25.pkl"
CHROMA_DIR = INDEX_DIR / "chroma"
CHROMA_COLLECTION = "onlinekhabar_passages"

# Free sentence-transformers model trained for query -> passage search.
EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
CHUNK_WORDS = 160        # target passage length for the embedding model
TITLE_WEIGHT = 3         # the title is counted this many times in BM25

# --- 4. Retrieval and ranking -------------------------------------------------
TOP_K = 10
CANDIDATES = 50          # how deep each ranker goes before rank fusion
DENSE_PASSAGES = 200     # passages pulled from the vector DB, then grouped by article
RRF_K = 60               # reciprocal rank fusion constant (Cormack et al., 2009)

# --- 5. Evaluation ------------------------------------------------------------
QUERIES_PATH = EVAL_DIR / "queries.json"
JUDGMENTS_PATH = EVAL_DIR / "judgments.json"
RESULTS_PATH = EVAL_DIR / "results.md"
EVAL_K = 5

METHODS = {
    "keyword": "Keyword (BM25)",
    "semantic": "Semantic (embeddings)",
    "hybrid": "Hybrid (RRF)",
}
