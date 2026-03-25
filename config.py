# config.py

import os

BOOK_PATH = "data/book.pdf"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_BATCH_SIZE = 16

TOP_K = 5
SIMILARITY_THRESHOLD =  0.55

HF_TOKEN = os.getenv("HF_TOKEN")
LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
