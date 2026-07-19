"""
ingest.py — converts your PDFs into a searchable index.

For every PDF in the papers/ folder, this script:
  1. Renders each page to a PNG image (so Gemini can read figures and tables)
  2. Extracts the text from each page (used for searching)
  3. Builds a FAISS index from the page text embeddings

You only need to run this once, or again whenever you add new papers.

    python -m src.ingest
"""

import json

import faiss
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer

from src.config import (
    DPI,
    EMBED_MODEL,
    INDEX_DIR,
    INDEX_PATH,
    PAGES_DIR,
    PAPERS_DIR,
    RECORDS_PATH,
)


def render_pages():
    """
    Go through every PDF in papers/, render each page to a PNG,
    and extract the text. Returns a list of page records.
    """
    PAGES_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(
            f"No PDFs found in {PAPERS_DIR}.\n"
            "Add your research papers there and run this script again."
        )

    records = []
    for pdf in pdfs:
        paper_id = pdf.stem
        print(f"  Processing: {paper_id}")
        doc = fitz.open(pdf)

        for page_num, page in enumerate(doc):
            # Save the page as an image
            img_path = PAGES_DIR / f"{paper_id}_p{page_num}.png"
            page.get_pixmap(dpi=DPI).save(img_path)

            # Save a record with the page text and image path
            records.append({
                "paper_id": paper_id,
                "page_num": page_num,
                "image_path": str(img_path),
                "text": page.get_text(),
            })

        doc.close()

    return records


def build_index(records):
    """
    Embed the text from each page and save a FAISS index to disk.
    The index lets us quickly find the most relevant pages for any question.
    """
    print("Building search index...")
    model = SentenceTransformer(EMBED_MODEL)

    # Embed all page texts into vectors
    vectors = model.encode(
        [r["text"] for r in records],
        normalize_embeddings=True,  # needed for cosine similarity search
        show_progress_bar=True,
    ).astype("float32")

    # Build the FAISS index and save it
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))
    RECORDS_PATH.write_text(json.dumps(records))

    return index


def main():
    print("Starting ingest...\n")
    records = render_pages()
    build_index(records)

    n_papers = len({r["paper_id"] for r in records})
    print(f"\nDone! Indexed {len(records)} pages from {n_papers} papers.")
    print(f"  Index saved to:   {INDEX_PATH}")
    print(f"  Records saved to: {RECORDS_PATH}")


if __name__ == "__main__":
    main()
