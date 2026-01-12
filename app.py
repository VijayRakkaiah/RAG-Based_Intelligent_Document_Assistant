import streamlit as st
import tempfile

from rag_pipeline import (
    load_pdf,
    split_documents,
    create_faiss_index,
    retrieve_context,
    generate_answer
)

st.set_page_config(page_title="RAG Document Assistant", layout="wide")

st.title("📄 RAG-Based Intelligent Document Assistant")
st.write("Ask questions from your documents using **Groq + LLaMA-3**")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        file_path = tmp_file.name

    with st.spinner("Processing document..."):
        documents = load_pdf(file_path)
        chunks = split_documents(documents)
        index, texts = create_faiss_index(chunks)

    st.success("Document processed successfully!")

    query = st.text_input("Ask a question from the document:")

    if query:
        with st.spinner("Generating answer..."):
            context = retrieve_context(query, index, texts)
            answer = generate_answer(query, context)

        st.subheader("📌 Answer")
        st.write(answer)
