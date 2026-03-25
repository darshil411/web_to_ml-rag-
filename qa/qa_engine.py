# qa/qa_engine.py

from turtle import st
from typing import Dict
from urllib import response
from config import TOP_K, SIMILARITY_THRESHOLD
from processing.embeddings import embed_texts
from qa.prompt import SYSTEM_PROMPT, EXAM_MODE_PROMPT, STUDY_MODE_PROMPT

from huggingface_hub import InferenceClient # pyright: ignore[reportMissingImports]
import os
# qa/qa_engine.py

from huggingface_hub import InferenceClient # pyright: ignore[reportMissingImports]
from config import HF_TOKEN
from processing.embeddings import embed_texts
from qa.prompt import SYSTEM_PROMPT, EXAM_MODE_PROMPT, STUDY_MODE_PROMPT
from config import TOP_K, SIMILARITY_THRESHOLD

from config import HF_TOKEN, LLM_MODEL  


def get_llm_client():
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN not found. Check .env file.")
    return InferenceClient(
        model=LLM_MODEL,
        token=HF_TOKEN
    )



def run_qa(
    question: str,
    mode: str,
    chunks: list,
    faiss_index
) -> Dict:
    """
    Returns:
    {
      answer: str,
      pages: list[int],
      confidence: str,
      sources: list[str]
    }
    """

    # 1. Embed query
    query_embedding = embed_texts([question])

    # 2. Retrieve
    indices, scores = faiss_index.search(query_embedding, TOP_K)

    # 3. Threshold guardrail
    if scores[0] < SIMILARITY_THRESHOLD:
        return {
            "answer": "The answer is not found in the provided book.",
            "pages": [],
            "confidence": "Low",
            "sources": []
        }

    # 4. Collect sources
    retrieved_chunks = [chunks[i] for i in indices]

    pages = sorted(
        list({c["metadata"]["page"] for c in retrieved_chunks})
    )

    context = ""
    for c in retrieved_chunks:
        context += f"[Page {c['metadata']['page']}]\n{c['text']}\n\n"

    # 5. Prompt assembly
    mode_prompt = EXAM_MODE_PROMPT if mode == "Exam" else STUDY_MODE_PROMPT

    final_prompt = f"""
{SYSTEM_PROMPT}

{mode_prompt}

Book Excerpts:
{context}

Question:
{question}

Answer:
"""

    # 6. LLM call
    client = get_llm_client()
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "user",
                "content": final_prompt
            }
        ],
        max_tokens=300,
        temperature=0.1
    )

    answer_text = response.choices[0].message.content.strip()


    confidence = "High" if scores[0] > 0.5 else "Medium"
    
    return {
        "answer": answer_text,
        "pages": pages,
        "confidence": confidence,
        "sources": [c["text"] for c in retrieved_chunks]
    }

