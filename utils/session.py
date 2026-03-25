# utils/session.py

import streamlit as st

def init_session():
    defaults = {
        "pages": None,
        "chunks": None,
        "embeddings": None,
        "faiss_index": None
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
