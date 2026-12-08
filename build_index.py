"""Steps 2 and 3 - Text preparation and indexing.

Builds both indexes so the three search methods can be compared:

* sparse: BM25 over stemmed tokens (rank_bm25), saved as a pickle
* dense:  sentence-transformers embeddings of article passages, stored in a
          ChromaDB vector database (cosine similarity)

The hybrid method needs no index of its own: it fuses the two rankings.

    python build_index.py
"""
import json
import pickle
import shutil

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import config
import preprocess


def load_raw() -> list[dict]:
    if not config.RAW_PATH.exists():
        raise SystemExit(f"{config.RAW_PATH} not found - run `python fetch_data.py` first.")
    with open(config.RAW_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # --- text preparation -----------------------------------------------------
    articles = [preprocess.clean_article(raw) for raw in load_raw()]
    empty = sum(1 for a in articles if not a["text"])
    with open(config.CLEAN_PATH, "w", encoding="utf-8") as f:
        for article in articles:
            f.write(json.dumps(article, ensure_ascii=False) + "\n")
    print(f"Cleaned {len(articles)} articles ({empty} with no body text) -> {config.CLEAN_PATH}")

    # --- sparse index: BM25 ---------------------------------------------------
    corpus = [preprocess.bm25_tokens(a) for a in articles]
    bm25 = BM25Okapi(corpus)
    with open(config.BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "ids": [a["id"] for a in articles]}, f)
    print(f"BM25 index: {len(corpus)} documents, {len(bm25.idf)} distinct terms -> {config.BM25_PATH}")

    # --- dense index: embeddings in a vector database --------------------------
    ids, passages, documents, metadatas = [], [], [], []
    for article in articles:
        for n, chunk in enumerate(preprocess.chunk_article(article)):
            ids.append(f"{article['id']}-{n}")
            passages.append(preprocess.passage_for_embedding(article["title"], chunk))
            documents.append(chunk)
            metadatas.append({"article_id": article["id"], "chunk": n})

    model = SentenceTransformer(config.EMBEDDING_MODEL)
    print(f"Embedding {len(passages)} passages with {config.EMBEDDING_MODEL} on {model.device} ...")
    embeddings = model.encode(
        passages, batch_size=64, show_progress_bar=True, normalize_embeddings=True
    )

    if config.CHROMA_DIR.exists():
        shutil.rmtree(config.CHROMA_DIR)  # rebuild from scratch, no stale passages
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    collection = client.create_collection(
        config.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"}
    )
    batch = 2000
    for start in range(0, len(ids), batch):
        end = start + batch
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
    print(f"Vector DB: {collection.count()} passages ({embeddings.shape[1]} dims) -> {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
