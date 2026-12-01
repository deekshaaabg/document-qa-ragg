import os

import numpy as np
import streamlit as st

from rag import read_pdf, split_into_chunks, embed_texts, answer_question

st.set_page_config(page_title="Document Q&A", page_icon="📄")
st.title("📄 Document Q&A Chatbot")
st.write("Upload a PDF and ask questions about it.")


def load_vectors(chunks, cache_file):
    # Reuse saved embeddings if they exist
    if os.path.exists(cache_file):
        saved = np.load(cache_file)
        if len(saved) == len(chunks):
            return saved
    vectors = np.array(embed_texts(chunks))
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    np.save(cache_file, vectors)
    return vectors


uploaded = st.file_uploader("Upload a PDF", type="pdf")

# Decide which document to use
if uploaded:
    doc_key = uploaded.name
    source = uploaded
    cache_file = f"vectors_{uploaded.name}.npy"
else:
    doc_key = "sample.pdf"
    source = "sample.pdf"
    cache_file = "vectors.npy"
    st.info("No file uploaded, so we are using sample.pdf.")

# Prepare the document only when it changes
if st.session_state.get("doc_key") != doc_key:
    with st.spinner("Reading the document and creating embeddings. The first time can take a few minutes..."):
        text = read_pdf(source)
        chunks = split_into_chunks(text)
        vectors = load_vectors(chunks, cache_file)
    st.session_state.doc_key = doc_key
    st.session_state.chunks = chunks
    st.session_state.vectors = vectors
    st.session_state.messages = []

# Show the chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat box
question = st.chat_input("Ask a question about the document")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = answer_question(
                question,
                st.session_state.chunks,
                st.session_state.vectors,
            )
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})