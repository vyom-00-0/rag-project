"""
Runs the RAG pipeline against a labeled question set and scores it with
RAGAS on three metrics:

- faithfulness:       does the answer only say things the retrieved context
                       actually supports? (catches hallucination)
- answer_relevancy:   does the answer actually address the question asked?
- context_precision:  did retrieval surface the useful chunks near the top,
                       or bury them under noise?

Why this matters for your portfolio: this script and its output (a table +
chart) is the single strongest piece of evidence you can put in your README
that you understand production RAG, not just "call an LLM with some
context." Run this, screenshot the results table, put it in your README.

Note: RAGAS defaults to OpenAI as its judge LLM. Since this project is built
to be free/open-source end to end, this script configures RAGAS to use Groq
(the same free Llama model already powering the app) as the judge instead,
via the langchain-groq wrapper. The embedding metric (context_precision)
uses the same local bge-small model already used for retrieval.

Usage:
    1. Fill in evaluation/eval_dataset.json with real Q&A pairs from your
       indexed documents.
    2. pip install -r evaluation/requirements.txt
    3. python run_eval.py   (run from inside the evaluation/ folder)
"""
import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "backend", ".env"))

from app.vectorstore import hybrid_search
from app.generation import generate_answer
from app.config import GROQ_API_KEY, GROQ_MODEL, EMBEDDING_MODEL

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.run_config import RunConfig

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


def build_judge():
    """RAGAS needs an LLM to judge answers and an embedding model for
    context_precision. Both are wired to free/open-source options here."""
    judge_llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name=GROQ_MODEL, temperature=0)
    judge_embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return judge_llm, judge_embeddings


def run():
    with open(os.path.join(os.path.dirname(__file__), "eval_dataset.json")) as f:
        eval_set = json.load(f)

    questions, ground_truths, answers, contexts = [], [], [], []

    print(f"Running {len(eval_set)} questions through the RAG pipeline...\n")
    for item in eval_set:
        chunks = hybrid_search(item["question"])
        answer, _ = generate_answer(item["question"], chunks)

        questions.append(item["question"])
        ground_truths.append(item["ground_truth"])
        answers.append(answer)
        contexts.append([c["text"] for c in chunks])
        print(f"  done: {item['question'][:60]}")

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    judge_llm, judge_embeddings = build_judge()

    print("\nScoring with RAGAS (this calls the judge LLM once per metric per question)...")
    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=judge_llm,
        embeddings=judge_embeddings,
        # Groq's free tier has fairly tight rate limits. max_workers=1 means
        # one judge call at a time (slower, but won't trip the rate limit).
        # max_retries/max_wait let RAGAS back off and retry automatically
        # instead of silently hanging when a rate limit is hit.
        run_config=RunConfig(max_workers=1, max_retries=10, max_wait=90),
    )
    df = results.to_pandas()

    print("\n=== RAGAS Evaluation Results ===\n")
    print(df[["question", "faithfulness", "answer_relevancy", "context_precision"]].to_string(index=False))
    print("\n--- Averages (put these in your README) ---")
    print(df[["faithfulness", "answer_relevancy", "context_precision"]].mean())

    out_path = os.path.join(os.path.dirname(__file__), "eval_results.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    run()
