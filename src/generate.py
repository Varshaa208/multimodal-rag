"""
generate.py — sends retrieved pages to Gemini and gets an answer.

Supports two modes:
  - "text"       → sends extracted page text (simpler baseline)
  - "multimodal" → sends page images (lets the model read figures and tables)

The evaluation compares both modes to show where images help.
"""

import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.config import GEN_MODEL

# Load GEMINI_API_KEY from the .env file
load_dotenv()

_client = None


def _get_client():
    """Create the Gemini client once and reuse it."""
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key or api_key == "...":
            raise SystemExit(
                "GEMINI_API_KEY not found.\n"
                "Make sure you have a .env file with your key:\n"
                "  GEMINI_API_KEY=your_key_here\n"
                "Get a free key at https://aistudio.google.com/apikey"
            )
        _client = genai.Client(api_key=api_key)
    return _client


def _call_model(contents):
    """
    Send a request to Gemini. Retries up to 5 times with increasing delays
    because the free tier allows only ~15 requests per minute.
    """
    for attempt in range(5):
        try:
            resp = _get_client().models.generate_content(
                model=GEN_MODEL,
                contents=contents,
            )
            return resp.text or ""
        except Exception as e:
            if attempt == 4:
                raise
            wait = 2 ** attempt  # waits: 1s, 2s, 4s, 8s
            print(f"  Gemini error (attempt {attempt + 1}/5), retrying in {wait}s... {e}")
            time.sleep(wait)


# The instruction prepended to every request
INSTRUCTION = (
    "Answer the question using ONLY the provided pages. "
    "Cite the page number(s) you used. "
    "If the answer is not in the pages, say so."
)


def _build_text_prompt(question, pages):
    """Build a plain-text prompt using extracted page text."""
    context = "\n\n".join(
        f"[Page {p['page_num']}]\n{p['text']}" for p in pages
    )
    return [f"{INSTRUCTION}\n\nPAGES:\n{context}\n\nQUESTION: {question}"]


def _build_image_prompt(question, pages):
    """Build a multimodal prompt by attaching page images."""
    parts = []
    for p in pages:
        with open(p["image_path"], "rb") as f:
            parts.append(
                types.Part.from_bytes(data=f.read(), mime_type="image/png")
            )
    page_nums = [p["page_num"] for p in pages]
    parts.append(
        f"{INSTRUCTION}\n\nThe images above are pages {page_nums}. QUESTION: {question}"
    )
    return parts


def generate(question, pages, mode="multimodal"):
    """
    Answer a question from the retrieved pages.

    Args:
        question: the user's question
        pages:    list of page records from retrieve()
        mode:     "multimodal" (default) or "text"

    Returns:
        dict with 'answer' (str) and 'cited_pages' (list of ints)
    """
    if mode == "multimodal":
        contents = _build_image_prompt(question, pages)
    else:
        contents = _build_text_prompt(question, pages)

    answer = _call_model(contents)

    return {
        "answer": answer,
        "cited_pages": [p["page_num"] for p in pages],
    }
