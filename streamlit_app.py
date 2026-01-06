import os
import openai
import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

# ---------- OpenRouter Setup ----------
openai.api_key = os.getenv("OPENROUTER_API_KEY")
openai.base_url = "https://openrouter.ai/api/v1"

st.title("📄 Simple RAG Chatbot")

# ---------- Documents ----------
documents = [
    "Construction project delays are caused by poor planning.",
    "Material shortages impact construction timelines.",
    "Weather conditions can delay construction activities.",
    "Labor shortages affect project schedules."
]

# ---------- Chunking ----------
chunks = documents

# ---------- Embeddings ----------
@st.cache_resource
def load_model_and_index():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))

    return model, index

model, index = load_model_and_index()

# ---------- User Query ----------
query = st.text_input("Ask a question:")

if query:
    # ---------- Retrieval ----------
    query_embedding = model.encode([query])
    _, indices = index.search(query_embedding, 3)
    retrieved_chunks = [chunks[i] for i in indices[0]]

    # ---------- Show Retrieved Context ----------
    st.subheader("🔍 Retrieved Context")
    for chunk in retrieved_chunks:
        st.write("-", chunk)

    # ---------- Prompt ----------
    context_text = "\n".join(retrieved_chunks)

    prompt = f"""
You are an AI assistant.

Answer the question using ONLY the information provided in the context.
If the answer is not present in the context, say "I don't know".

Context:
{context_text}

Question:
{query}
"""

    # ---------- OpenRouter Call ----------
    response = openai.ChatCompletion.create(
        model="mistralai/mistral-7b-instruct",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    answer = response.choices[0].message.content

    # ---------- Final Answer ----------
    st.subheader("✅ Final Answer")
    st.write(answer)
