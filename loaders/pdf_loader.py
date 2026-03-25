# loaders/pdf_loader.py

import fitz  # PyMuPDF

def load_pdf_pagewise(pdf_path: str):
    pages = []
    doc = fitz.open(pdf_path)

    for i, page in enumerate(doc):
        text = page.get_text("text")
        if text.strip():
            pages.append({
                "page": i + 1,   # 1-based
                "text": text.strip()
            })

    return pages
