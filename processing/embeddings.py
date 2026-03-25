

# processing/embeddings.py

from huggingface_hub import InferenceClient # pyright: ignore[reportMissingImports]
from config import HF_TOKEN, EMBEDDING_MODEL, EMBEDDING_BATCH_SIZE
import numpy as np
from typing import List

def get_hf_client():
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN not found. Check .env file.")
    return InferenceClient(model=EMBEDDING_MODEL, token=HF_TOKEN)

def embed_texts(texts: List[str]) -> np.ndarray:
    client = get_hf_client()
    embeddings = []

    for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[i:i + EMBEDDING_BATCH_SIZE]
        response = client.feature_extraction(batch)
        embeddings.extend(response)

    # Force the array to be 2D
    arr = np.array(embeddings, dtype="float32")
    if arr.ndim == 1 and len(texts) > 0:
        arr = arr.reshape(1, -1)
    return arr