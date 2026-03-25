# app.py

import os
import streamlit as st
from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]
load_dotenv()
from config import BOOK_PATH
from loaders.pdf_loader import load_pdf_pagewise
from processing.chunker import chunk_pages
from processing.embeddings import embed_texts
from vectorstore.faiss_index import FaissIndex  # pyright: ignore[reportMissingImports]
from utils.session import init_session
from qa.qa_engine import run_qa

# ============================================================================
# PAGE CONFIGURATION & CUSTOM CSS
# ============================================================================

st.set_page_config(
    page_title="Knowledge-Driven QA",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for the color scheme and styling
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Merriweather:wght@300;400;700&family=Inter:wght@400;500;600;700&display=swap');
    
    /* Main background */
    .stApp {
        background-color: #F8FAFC;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Custom header styling */
    .main-header {
        background: linear-gradient(135deg, #1A365D 0%, #2D4A7C 100%);
        padding: 2rem 2.5rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(26, 54, 93, 0.1);
    }
    
    .main-header h1 {
        font-family: 'Merriweather', serif;
        color: #FFFFFF;
        font-size: 2.5rem;
        margin: 0;
        font-weight: 700;
    }
    
    .main-header p {
        font-family: 'Inter', sans-serif;
        color: #E2E8F0;
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
    }
    
    /* Knowledge boundary badge */
    .knowledge-badge {
        display: inline-block;
        background-color: #059669;
        color: white;
        padding: 0.5rem 1.2rem;
        border-radius: 20px;
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        font-weight: 600;
        margin-top: 1rem;
        box-shadow: 0 2px 4px rgba(5, 150, 105, 0.2);
    }
    
    /* Answer card styling */
    .answer-card {
        background-color: #FFFFFF;
        padding: 2rem;
        border-radius: 12px;
        border-left: 4px solid #D97706;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        margin: 1.5rem 0;
    }
    
    .answer-card h3 {
        font-family: 'Merriweather', serif;
        color: #1A365D;
        font-size: 1.5rem;
        margin-top: 0;
        margin-bottom: 1rem;
    }
    
    .answer-text {
        font-family: 'Merriweather', serif;
        color: #1E293B;
        font-size: 1.1rem;
        line-height: 1.8;
    }
    
    /* Citation chips */
    .citation-chip {
        display: inline-block;
        background-color: #D97706;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 16px;
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
        box-shadow: 0 2px 4px rgba(217, 119, 6, 0.2);
    }
    
    /* Confidence indicator */
    .confidence-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        font-weight: 600;
        margin-top: 0.5rem;
    }
    
    .confidence-high {
        background-color: #D1FAE5;
        color: #065F46;
        border: 1px solid #059669;
    }
    
    .confidence-medium {
        background-color: #FEF3C7;
        color: #92400E;
        border: 1px solid #D97706;
    }
    
    .confidence-low {
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #DC2626;
    }
    
    /* Source preview card */
    .source-card {
        background-color: #F8FAFC;
        padding: 1rem;
        border-radius: 8px;
        border-left: 3px solid #059669;
        margin: 0.8rem 0;
        font-family: 'Inter', sans-serif;
    }
    
    .source-card-header {
        color: #059669;
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 0.5rem;
    }
    
    .source-text {
        color: #475569;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    
    /* Question input styling */
    .stTextInput > div > div > input {
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        padding: 1rem;
        border-radius: 8px;
        border: 2px solid #E2E8F0;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #1A365D;
        box-shadow: 0 0 0 3px rgba(26, 54, 93, 0.1);
    }
    
    /* Radio buttons styling */
    .stRadio > label {
        font-family: 'Inter', sans-serif;
        color: #1A365D;
        font-weight: 600;
        font-size: 1rem;
    }
    
    /* Spinner customization */
    .stSpinner > div {
        border-top-color: #1A365D !important;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        font-family: 'Inter', sans-serif;
        color: #1A365D;
        font-weight: 600;
        background-color: #F8FAFC;
        border-radius: 8px;
    }
    
    /* Divider */
    hr {
        margin: 2rem 0;
        border: none;
        border-top: 2px solid #E2E8F0;
    }
    
    /* Success message */
    .element-container .stSuccess {
        background-color: #D1FAE5;
        color: #065F46;
        border-left: 4px solid #059669;
        font-family: 'Inter', sans-serif;
    }
    
    /* Mode selector container */
    .mode-container {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1.5rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    
    /* Question container */
    .question-container {
        background-color: #FFFFFF;
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1.5rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# INITIALIZE SESSION
# ============================================================================

init_session()

# ============================================================================
# HEADER
# ============================================================================

# Get book name from path
book_name = os.path.basename(BOOK_PATH)

st.markdown(f"""
<div class="main-header">
    <h1>📘 Knowledge-Driven Question Answering</h1>
    <p>Ask questions and get precise answers from your reference material</p>
    <div class="knowledge-badge">📖 Active Source: {book_name}</div>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# SYSTEM INITIALIZATION
# ============================================================================

if not os.path.exists(BOOK_PATH):
    st.error("⚠️ Preloaded book not found. System cannot start.")
    st.stop()

# Step 1: Load book
if st.session_state.pages is None:
    with st.spinner("📖 Loading reference book..."):
        st.session_state.pages = load_pdf_pagewise(BOOK_PATH)

# Step 2: Chunk pages
if st.session_state.chunks is None:
    with st.spinner("✂️ Chunking book by page..."):
        st.session_state.chunks = chunk_pages(st.session_state.pages)

## Step 3: Generate embeddings
if st.session_state.embeddings is None:
    with st.spinner("🧮 Generating embeddings..."):
        texts = [c["text"] for c in st.session_state.chunks]
        if not texts:
            st.error("No text found in the PDF. Please check the file.")
            st.stop()
        st.session_state.embeddings = embed_texts(texts)

# Step 4: Build FAISS index
if st.session_state.faiss_index is None:
    # Check if embeddings is a valid 2D array
    if st.session_state.embeddings.ndim < 2:
         st.error("Embeddings were not generated correctly. Check your API connection.")
         st.stop()
    with st.spinner("🔍 Building FAISS index..."):
        st.session_state.faiss_index = FaissIndex(st.session_state.embeddings)
st.success("✅ System ready. You can now ask questions from the book.")

# ============================================================================
# QUESTION ANSWERING INTERFACE
# ============================================================================

st.divider()

# Mode selection in a card
st.markdown('<div class="mode-container">', unsafe_allow_html=True)
st.markdown("#### 🎯 Select Answer Mode")
mode = st.radio(
    "Choose how you want the answer formatted:",
    ["Exam", "Study"],
    horizontal=True,
    help="**Exam mode**: Concise, direct answers. **Study mode**: Detailed explanations with context.",
    label_visibility="collapsed"
)
st.markdown('</div>', unsafe_allow_html=True)

# Question input in a card
st.markdown('<div class="question-container">', unsafe_allow_html=True)
st.markdown("#### 💬 Ask Your Question")
question = st.text_input(
    "Type your question here",
    placeholder="e.g., What are the main causes of climate change?",
    label_visibility="collapsed"
)
st.markdown('</div>', unsafe_allow_html=True)

# ============================================================================
# PROCESS QUESTION AND DISPLAY ANSWER
# ============================================================================

if question:
    with st.spinner("🔎 Searching book and generating answer..."):
        result = run_qa(
            question=question,
            mode=mode,
            chunks=st.session_state.chunks,
            faiss_index=st.session_state.faiss_index
        )
    
    # Display answer in a styled card
    st.markdown('<div class="answer-card">', unsafe_allow_html=True)
    st.markdown('<h3>📝 Answer</h3>', unsafe_allow_html=True)
    st.markdown(f'<div class="answer-text">{result["answer"]}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Create two columns for metadata
    col1, col2 = st.columns(2)
    
    with col1:
        # Display page references with citation chips
        if result["pages"]:
            st.markdown("**📄 Pages Referenced:**")
            pages_html = " ".join([
                f'<span class="citation-chip">Page {page}</span>' 
                for page in sorted(result["pages"])
            ])
            st.markdown(pages_html, unsafe_allow_html=True)
        else:
            st.markdown("**📄 Pages Referenced:** None")
    
    with col2:
        # Display confidence with styled badge
        confidence = result["confidence"]
        if confidence in ["High", "high"]:
            confidence_class = "confidence-high"
            icon = "✅"
        elif confidence in ["Medium", "medium", "Moderate", "moderate"]:
            confidence_class = "confidence-medium"
            icon = "⚠️"
        else:
            confidence_class = "confidence-low"
            icon = "❓"
        
        st.markdown("**🎯 Confidence Level:**")
        st.markdown(
            f'<span class="confidence-badge {confidence_class}">{icon} {confidence}</span>',
            unsafe_allow_html=True
        )
    
    # Display sources in an expander with styled cards
    if result["sources"]:
        with st.expander("📚 View Source Text from Book", expanded=False):
            for i, source in enumerate(result["sources"], start=1):
                st.markdown(
                    f'<div class="source-card">'
                    f'<div class="source-card-header">Source {i}</div>'
                    f'<div class="source-text">{source}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

# ============================================================================
# FOOTER
# ============================================================================

st.divider()

# Add helpful information at the bottom
with st.expander("ℹ️ How to Use This System"):
    st.markdown("""
    ### Getting the Best Answers
    
    **Ask Specific Questions:**
    - ✅ "What are the three main principles of thermodynamics?"
    - ❌ "Tell me about physics"
    
    **Choose the Right Mode:**
    - **Exam Mode**: Get concise, to-the-point answers perfect for quick reference
    - **Study Mode**: Get detailed explanations with context for deeper understanding
    
    **Understanding Confidence Levels:**
    - **High**: Answer directly found in the source material
    - **Medium**: Answer inferred from multiple sources
    - **Low**: Limited information available in the book
    
    **Page References:**
    - Click on page numbers to know exactly where the information comes from
    - Use these references to verify and explore further in the original book
    """)

# Statistics in footer (optional)
if st.session_state.chunks:
    total_pages = len(st.session_state.pages) if st.session_state.pages else 0
    total_chunks = len(st.session_state.chunks)
    
    st.markdown("---")
    stats_col1, stats_col2, stats_col3 = st.columns(3)
    with stats_col1:
        st.metric("📄 Total Pages", total_pages)
    with stats_col2:
        st.metric("📊 Text Chunks", total_chunks)
    with stats_col3:
        st.metric("🎯 Mode", mode)
