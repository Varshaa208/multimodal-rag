"""
config.py — all the settings in one place.

If you want to change a model, a path, or a default value,
this is the only file you need to edit.
"""

from pathlib import Path

# Project root (the folder containing this file's parent)
ROOT = Path(__file__).resolve().parent.parent

# Where to look for your PDF papers
PAPERS_DIR = ROOT / "papers"

# Where the rendered page images get saved (auto-created by ingest)
PAGES_DIR = ROOT / "data" / "pages"

# Where the search index gets saved (auto-created by ingest)
INDEX_DIR = ROOT / "data" / "index"
INDEX_PATH = INDEX_DIR / "pages.faiss"
RECORDS_PATH = INDEX_DIR / "records.json"

# The embedding model used to search pages by text similarity.
# all-MiniLM-L6-v2 is small, fast, and runs on CPU — good enough for this.
EMBED_MODEL = "all-MiniLM-L6-v2"

# How many pages to retrieve per question by default
DEFAULT_K = 3

# Gemini model used for generating answers.
# gemini-2.5-flash is free on Google AI Studio and supports image input.
GEN_MODEL = "gemini-2.5-flash"

# Resolution for rendering PDF pages to images.
# 150 DPI gives readable text without making the images too large.
DPI = 150
