"""
app.py — launches the Gradio web UI.

Type a question, choose how many pages to retrieve, and hit Submit.
The app retrieves the most relevant pages from your PDFs and sends them
to Gemini, which reads the page images and writes a grounded answer.

Run it from the project folder:
    python app.py
Then open http://127.0.0.1:7860 in your browser.
"""

import gradio as gr

from src.generate import generate
from src.retrieve import retrieve


def ask(question, k):
    if not question.strip():
        return "Please type a question first.", None

    pages = retrieve(question, int(k))
    result = generate(question, pages, mode="multimodal")

    # Show which pages were used at the bottom of the answer
    sources = ", ".join(f"{p['paper_id']} p{p['page_num']}" for p in pages)
    answer = f"{result['answer']}\n\n— sources: {sources}"

    # Show the top matched page as an image
    top_image = pages[0]["image_path"] if pages else None

    return answer, top_image


demo = gr.Interface(
    fn=ask,
    inputs=[
        gr.Textbox(
            label="Question",
            placeholder="e.g. What does Figure 3 show?",
        ),
        gr.Slider(1, 5, value=3, step=1, label="pages to retrieve (k)"),
    ],
    outputs=[
        gr.Textbox(label="Answer"),
        gr.Image(label="Top source page", type="filepath"),
    ],
    title="Chat with Research Papers (Multimodal RAG)",
    description="Finds the most relevant pages from your PDFs and lets a vision model read and answer from them.",
)


if __name__ == "__main__":
    demo.launch()
