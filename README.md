# Multimodal RAG for Research Papers

A tool that lets you ask questions about research papers — including questions about figures, tables, and equations — and get answers grounded in the actual page content.

## Why this exists

Standard text-based RAG extracts text from PDFs and searches that. The problem is that result tables get flattened into word soup, equations come out garbled, and figures are completely invisible. This project retrieves the **page image** instead and sends it to a vision model, which can actually read what's on the page.

The evaluation compares text-only vs multimodal RAG across four question types (prose, table, figure, equation) to measure how much the image approach helps.

## How it works

1. **Ingest** — renders every PDF page to an image, extracts the text, embeds it, and builds a FAISS search index
2. **Retrieve** — finds the most relevant pages for a question using text similarity
3. **Generate** — sends the page images to Gemini, which reads them and writes an answer with page citations
4. **UI** — a simple Gradio web interface to ask questions and see answers

## Setup

**Requirements:** Python 3.10+

```bash
# 1. Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up your API key
#    Get a free Gemini key at https://aistudio.google.com/apikey
copy .env.example .env      # Windows
cp .env.example .env        # macOS / Linux
# Then open .env and replace ... with your actual key

# 4. Add your PDFs
#    Drop your research paper PDFs into the papers/ folder

# 5. Build the search index (run once, or again when you add papers)
python -m src.ingest
```

## Running

**Web UI:**
```bash
python app.py
```
Open http://127.0.0.1:7860 in your browser.

**Evaluation (text-only vs multimodal):**
```bash
python -m src.evaluate
```
This runs both pipelines over `eval/questions.json` and prints accuracy by question type.

**Quick retrieval test:**
```bash
python -m src.retrieve "What dataset did the authors use?"
```

## Project structure

```
papers/          ← put your PDF papers here
data/
  pages/         ← rendered page images (auto-generated)
  index/         ← FAISS index (auto-generated)
eval/
  questions.json ← graded questions for evaluation
src/
  config.py      ← all settings (models, paths, defaults)
  ingest.py      ← PDF → images + search index
  retrieve.py    ← search the index
  generate.py    ← call Gemini with retrieved pages
  evaluate.py    ← run the experiment and print results
app.py           ← Gradio web UI
```

## Results

| Question type | Text-only | Multimodal |
|---------------|-----------|------------|
| text          | —         | —          |
| table         | —         | —          |
| figure        | —         | —          |
| equation      | —         | —          |

*Run `python -m src.evaluate` to fill this in.*

## Papers used

- Detection of Breast Cancer Using Machine Learning and Deep Learning Methods
- Enhanced Pre-Trained Xception Model Transfer Learned for Breast Cancer Detection
- Enhanced Breast Cancer Detection in Multiple Imaging Modalities using Deep Learning
- Enhancing Breast Cancer Diagnosis with Channel-Wise Attention Mechanisms
- Enhancing the Breast Histopathology Image Analysis for Cancer Detection Using VAE
- Histopathological Image Classification of Breast Cancer using EfficientNet
- Imbalanced Histopathological Breast Cancer Image Classification with CNN
- Improved Breast Cancer Classification through Combining Transfer Learning and Attention
- Improved Multi-Classification of Breast Cancer Histopathological Images
- A Magnification-Independent Method for Breast Cancer Classification using Transfer Learning
