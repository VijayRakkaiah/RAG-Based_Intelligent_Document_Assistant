import os
from dotenv import load_dotenv

from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load environment variables
load_dotenv()

# Initialize Groq client
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Load embedding model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# 1. Load PDF
# -----------------------------
def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents

# -----------------------------
# 2. Split into chunks
# -----------------------------
def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(documents)
    return chunks

# -----------------------------
# 3. Create embeddings & FAISS index
# -----------------------------
def create_faiss_index(chunks):
    texts = [chunk.page_content for chunk in chunks]
    embeddings = embedding_model.encode(texts)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return index, texts

# -----------------------------
# 4. Retrieve relevant chunks
# -----------------------------
def retrieve_context(query, index, texts, top_k=3):
    query_embedding = embedding_model.encode([query])
    distances, indices = index.search(np.array(query_embedding), top_k)

    retrieved_texts = [texts[i] for i in indices[0]]
    return "\n\n".join(retrieved_texts)

# -----------------------------
# 5. Generate answer using Groq
# -----------------------------
def generate_answer(query, context):
    prompt = f"""
You are an intelligent document assistant.
Answer the question ONLY using the context below.
If the answer is not present, say "Answer not found in document."

Context:
{context}

Question:
{query}
"""

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )

    return response.choices[0].message.content
