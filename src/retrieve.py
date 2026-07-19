"""
retrieve.py — searches the index for the most relevant pages.

Given a question, this finds the top-k pages whose text is most
similar to the question, using the same embedding model used in ingest.

The model and index are loaded once and reused across calls.
"""

import json

import faiss
from sentence_transformers import SentenceTransformer

from src.config import DEFAULT_K, EMBED_MODEL, INDEX_PATH, RECORDS_PATH

# Module-level cache so we don't reload on every question
_model = None
_index = None
_records = None


def _load():
    """Load the model, index, and records if not already loaded."""
    global _model, _index, _records

    if _index is None:
        if not INDEX_PATH.exists():
            raise SystemExit(
                "No index found. Run `python -m src.ingest` first."
            )
        print("Loading search index...")
        _model = SentenceTransformer(EMBED_MODEL)
        _index = faiss.read_index(str(INDEX_PATH))
        _records = json.loads(RECORDS_PATH.read_text())

    return _model, _index, _records


def retrieve(question, k=DEFAULT_K):
    """
    Find the k most relevant pages for a given question.
    Returns a list of page record dicts (paper_id, page_num, image_path, text).
    """
    model, index, records = _load()

    # Embed the question and search
    query_vec = model.encode([question], normalize_embeddings=True).astype("float32")
    _scores, indices = index.search(query_vec, k)

    return [records[i] for i in indices[0]]


if __name__ == "__main__":
    # Quick test — run as: python -m src.retrieve "your question here"
    import sys

    question = " ".join(sys.argv[1:]) or "What dataset did the authors use?"
    results = retrieve(question)

    print(f"\nTop {len(results)} pages for: '{question}'\n")
    for r in results:
        preview = r["text"].replace("\n", " ")[:120]
        print(f"  {r['paper_id']} — page {r['page_num']}")
        print(f"  {preview}...\n")
