# vectorstore/faiss_index.py

import faiss # pyright: ignore[reportMissingImports]
import numpy as np
from typing import List, Tuple

def normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.shape[0] == 0:
        return vectors
    faiss.normalize_L2(vectors)
    return vectors


class FaissIndex:
    def __init__(self, embeddings: np.ndarray):
        self.embeddings = normalize(embeddings)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int
    ) -> Tuple[List[int], List[float]]:
        query_embedding = normalize(query_embedding)
        scores, indices = self.index.search(query_embedding, top_k)
        return indices[0].tolist(), scores[0].tolist()
