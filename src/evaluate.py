"""
evaluate.py — runs the full experiment and prints results.

For every question in eval/questions.json, this:
  1. Retrieves the top-k pages
  2. Generates answers using both text-only and multimodal modes
  3. Uses Gemini itself to judge whether each answer is correct
  4. Prints accuracy by question type (text / table / figure / equation)
     and overall retrieval recall@k

Run from the project folder:
    python -m src.evaluate
"""

import json
from collections import defaultdict

from src.config import DEFAULT_K, ROOT
from src.generate import _call_model, generate
from src.retrieve import retrieve

QUESTIONS_PATH = ROOT / "eval" / "questions.json"
MODES = ("text", "multimodal")


def judge(question, gold_answer, model_answer):
    """
    Ask Gemini to decide if the model's answer matches the gold answer.
    Returns True if correct, False otherwise.
    """
    prompt = (
        f"Question: {question}\n"
        f"Gold answer: {gold_answer}\n"
        f"Model answer: {model_answer}\n\n"
        "Does the model answer match the gold answer? "
        "Reply with exactly one word: CORRECT or INCORRECT."
    )
    verdict = _call_model([prompt]).strip().upper()
    return verdict.startswith("CORRECT")


def run(k=DEFAULT_K):
    questions = json.loads(QUESTIONS_PATH.read_text())

    if not questions:
        raise SystemExit(
            f"{QUESTIONS_PATH} is empty — add your graded questions first."
        )

    print(f"Evaluating {len(questions)} questions with k={k}...\n")

    # acc[mode][question_type] = [correct_count, total_count]
    acc = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    recall_hits = 0

    for i, item in enumerate(questions, 1):
        pages = retrieve(item["question"], k)

        # Check if the gold page was actually retrieved
        retrieved_keys = {(p["paper_id"], p["page_num"]) for p in pages}
        if (item["paper_id"], item["gold_page"]) in retrieved_keys:
            recall_hits += 1

        # Run both pipelines and grade each answer
        for mode in MODES:
            result = generate(item["question"], pages, mode=mode)
            correct = judge(item["question"], item["gold_answer"], result["answer"])
            acc[mode][item["type"]][0] += int(correct)
            acc[mode][item["type"]][1] += 1

        print(f"  Graded {i}/{len(questions)}", end="\r")

    # Print results
    print("\n\n" + "=" * 50)
    print(f"Retrieval recall@{k}: {recall_hits}/{len(questions)} "
          f"({recall_hits / len(questions):.0%})\n")

    question_types = sorted({item["type"] for item in questions})
    header = f"{'Question type':<14}" + "".join(f"{m:>15}" for m in MODES)
    print(header)
    print("-" * len(header))

    for qtype in question_types:
        row = f"{qtype:<14}"
        for mode in MODES:
            correct, total = acc[mode][qtype]
            pct = correct / total if total else 0
            row += f"{pct:>14.0%} "
        print(row)

    print("=" * 50)


if __name__ == "__main__":
    run()
