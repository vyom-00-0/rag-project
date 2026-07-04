"""
Streamlit frontend for the internal-knowledge RAG assistant.

Why Streamlit for the frontend: it lets a backend-focused project ship a
usable UI in ~150 lines instead of a separate React app, while still
looking clean enough for a recruiter demo. Swap this for a React app later
if you want more visual polish — the backend API doesn't change either way.
"""
import streamlit as st
import requests
import os

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="Internal Knowledge Assistant", page_icon="📚", layout="wide")

st.title("📚 Internal Knowledge Assistant")
st.caption("Ask questions about your uploaded documents. Every answer is grounded in a cited source.")

with st.sidebar:
    st.header("Upload documents")
    uploaded_file = st.file_uploader("Add to the knowledge base", type=["pdf", "docx", "txt", "md"])
    if uploaded_file and st.button("Ingest document"):
        with st.spinner("Chunking, embedding, and indexing..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            try:
                resp = requests.post(f"{BACKEND_URL}/ingest", files=files, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Indexed {data['chunks_created']} chunks from {data['filename']}")
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    st.divider()
    try:
        health = requests.get(f"{BACKEND_URL}/health", timeout=10).json()
        st.metric("Chunks indexed", health.get("documents_indexed", "?"))
        st.caption(f"Backend status: {health.get('status')}")
    except Exception:
        st.warning("Backend not reachable yet.")

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["citations"]:
            with st.expander(f"📎 {len(turn['citations'])} source(s)"):
                for c in turn["citations"]:
                    page = f", p.{c['page']}" if c.get("page") else ""
                    st.markdown(f"**[{c['chunk_id']}] {c['source_document']}{page}** — relevance {c['relevance_score']}")
                    st.caption(c["text_snippet"])

question = st.chat_input("Ask something about your documents...")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating..."):
            try:
                resp = requests.post(f"{BACKEND_URL}/query", json={"question": question}, timeout=60)
                resp.raise_for_status()
                data = resp.json()
                st.write(data["answer"])
                if data["citations"]:
                    with st.expander(f"📎 {len(data['citations'])} source(s)"):
                        for c in data["citations"]:
                            page = f", p.{c['page']}" if c.get("page") else ""
                            st.markdown(f"**[{c['chunk_id']}] {c['source_document']}{page}** — relevance {c['relevance_score']}")
                            st.caption(c["text_snippet"])
                st.session_state.history.append({"question": question, "answer": data["answer"], "citations": data["citations"]})
            except Exception as e:
                st.error(f"Query failed: {e}")
