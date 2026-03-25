# processing/chunker.py

from typing import List, Dict
from config import CHUNK_SIZE, CHUNK_OVERLAP
from config import CHUNK_SIZE, CHUNK_OVERLAP

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        f"Invalid chunk config: CHUNK_OVERLAP ({CHUNK_OVERLAP}) "
        f"must be smaller than CHUNK_SIZE ({CHUNK_SIZE})"
    )

def chunk_page_text(page_text: str) -> List[str]:
    """
    Splits text into overlapping chunks based on word count.
    """
    words = page_text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        start = end - CHUNK_OVERLAP

        if start < 0:
            start = 0

    return chunks


def chunk_pages(pages: List[Dict]) -> List[Dict]:
    """
    Input:
        [
          { "page": 1, "text": "..." }
        ]

    Output:
        [
          {
            "text": "chunk text",
            "metadata": { "page": 1 }
          }
        ]
    """
    all_chunks = []

    for page in pages:
        page_number = page["page"]
        page_text = page["text"]

        page_chunks = chunk_page_text(page_text)

        for chunk in page_chunks:
            all_chunks.append({
                "text": chunk,
                "metadata": {
                    "page": page_number
                }
            })

    return all_chunks
