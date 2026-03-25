📘 Project Overview: Knowledge-Driven QA (RAG Bot)
This application allows users to perform semantic queries against a local document (PDF) and receive grounded, cited answers. Unlike a standard chatbot, this system strictly bounds its knowledge to the provided text, ensuring high factual accuracy and eliminating "hallucinations" by using a vector-search-first architecture.

🏗️ Technical Architecture
The system follows a modular four-stage pipeline:

Document Ingestion & Processing: Utilizing PyMuPDF to extract text pagewise, the system chunks content into manageable segments while maintaining metadata (page numbers) for precise citation tracking.

Vectorization: Text chunks are converted into high-dimensional vectors using Sentence-Transformers (sentence-transformers==2.2.2).

Semantic Retrieval: It utilizes a FAISS (Facebook AI Similarity Search) index with inner-product (IP) similarity and L2 normalization to perform lightning-fast nearest-neighbor searches.

Grounded Generation: The system passes the most relevant document excerpts to a Large Language Model via the Hugging Face InferenceClient, generating answers in either "Exam" (concise) or "Study" (detailed) modes.

🚀 Key Engineering Features
Dual Response Modes: A rule-based prompt engine that allows users to toggle between Exam Mode (direct, focused answers) and Study Mode (context-rich explanations).

Confidence Guardrails: The system calculates a confidence level based on semantic similarity scores. If the similarity falls below a defined threshold, it triggers a safety response: "The answer is not found in the provided book".

Transparent Citations: The UI dynamically renders Page Referenced chips and a Source Preview expander, allowing users to verify the LLM's claims against the original source text.

Production-Ready UI: A custom-styled Streamlit dashboard featuring glassmorphism elements, custom CSS, and real-time system status indicators.