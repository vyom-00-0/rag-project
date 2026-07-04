"""
Calls Groq (free, fast inference of open-weight Llama models) and forces
the model to cite which retrieved chunk supports each claim.

Why the prompt is written this way: the #1 failure mode of RAG demos is the
model answering from its own training knowledge instead of the retrieved
context, silently, with no way to tell. We prevent that two ways:
1. Numbered chunks in the prompt + an explicit instruction to cite [n] after
   every factual claim.
2. An explicit instruction to say "I don't know" if the context doesn't
   contain the answer, instead of guessing — this is the core trust
   guarantee of an internal-knowledge assistant.
"""
from groq import Groq
from app.config import GROQ_API_KEY, GROQ_MODEL
from app.models import Citation
from typing import List, Dict
import re

client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = """You are an internal company knowledge assistant. Answer the \
user's question using ONLY the numbered context chunks provided below. \
Rules:
1. After every factual claim, cite the chunk number it came from, like [1] or [2][3].
2. If the context does not contain the answer, say clearly that you don't have \
enough information in the knowledge base — never guess or use outside knowledge.
3. Be concise and direct."""


def build_context_block(chunks: List[Dict]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        page_info = f", page {c['page']}" if c.get("page") else ""
        lines.append(f"[{i}] (source: {c['source_document']}{page_info})\n{c['text']}")
    return "\n\n".join(lines)


def generate_answer(question: str, chunks: List[Dict]) -> tuple[str, List[Citation]]:
    if not chunks:
        return "I don't have any relevant documents indexed yet to answer that.", []

    context_block = build_context_block(chunks)
    user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,  # low temperature: we want faithful, not creative
    )
    answer = response.choices[0].message.content

    # Only surface citations the model actually referenced in the answer,
    # so the citation list matches what's really backing the response.
    cited_numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    citations = []
    for i, c in enumerate(chunks, start=1):
        if i in cited_numbers:
            citations.append(Citation(
                chunk_id=str(i),
                source_document=c["source_document"],
                page=c.get("page"),
                text_snippet=c["text"][:220] + ("..." if len(c["text"]) > 220 else ""),
                relevance_score=round(c.get("rerank_score", c.get("score", 0.0)), 3),
            ))
    return answer, citations
