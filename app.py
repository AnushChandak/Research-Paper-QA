"""Streamlit app:  streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from rag_assistant.pipeline import RAGPipeline

st.set_page_config(page_title="Research Paper Q&A Assistant", page_icon="📄", layout="wide")
st.title("📄 Research Paper Q&A Assistant")
st.caption("Upload research papers (PDF) and ask questions. Answers are grounded in the papers, with citations.")

with st.sidebar:
    st.header("Settings")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    retriever = st.selectbox("Retriever", ["hybrid", "bm25", "dense", "tfidf"])
    chunk_size = st.select_slider("Chunk size (words)", [100, 200, 400], value=200)
    k = st.slider("Passages to retrieve", 1, 8, 4)
    build = st.button("Build index", type="primary", disabled=not files)

if build and files:
    tmp = Path(tempfile.mkdtemp())
    paths = []
    for f in files:
        p = tmp / f.name
        p.write_bytes(f.getvalue())
        paths.append(p)
    with st.spinner("Reading papers and building the index..."):
        try:
            st.session_state.pipe = RAGPipeline.from_files(
                paths, chunk_size, int(chunk_size * 0.2), retriever=retriever, k=k)
            st.success(f"Indexed {len(st.session_state.pipe.chunks)} chunks from {len(paths)} paper(s).")
        except Exception as exc:
            st.error(f"Could not build the index: {exc}")

pipe = st.session_state.get("pipe")
question = st.text_input("Ask a question about your papers", disabled=pipe is None)
if pipe is None:
    st.info("Upload one or more PDFs in the sidebar and click **Build index**.")
elif question:
    res = pipe.ask(question)
    st.subheader("Answer")
    st.write(res["answer"])
    st.caption(f"Mode: {res['mode']} | Sources: {', '.join(res['citations'])}")
    with st.expander("Retrieved passages"):
        for s in res["sources"]:
            st.markdown(f"**{s['source']} - page {s['page']}** (score {s['score']})")
            st.write(s["text"])
