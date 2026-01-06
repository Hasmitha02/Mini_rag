# Mini RAG Chatbot

## Overview
This project implements a **simple Retrieval-Augmented Generation (RAG) chatbot**.  
It retrieves relevant information from a set of documents and generates grounded answers using a Large Language Model (LLM).

---

## Features
- Semantic retrieval using **FAISS**
- Document embeddings with **sentence-transformers**
- LLM-based answer generation using **OpenRouter (Mistral 7B)**
- Transparent display of **retrieved context** and **final answer**
- Simple **Streamlit interface** for local deployment

---

## How It Works

### 1. Document Processing
- Documents are split into **chunks** (for small examples, each document is a chunk)
- **Embeddings** are generated using `sentence-transformers` (`all-MiniLM-L6-v2`)

### 2. Vector Indexing and Retrieval
- Chunks are stored in a **FAISS vector index**
- For each user query:
  - The query is embedded using the same model
  - Top-k most similar chunks are retrieved using cosine similarity / L2 distance

### 3. Grounded Answer Generation
- A **prompt is built** using only the retrieved chunks
- **OpenRouter LLM (Mistral 7B)** generates an answer
- The system is instructed: *Answer only from context, say "I don't know" if information is missing*  
- Temperature is set to 0 to minimize hallucinations

---

## How to Run Locally

1. Clone the repository:

```bash
git clone https://github.com/yourusername/mini-rag-chatbot.git
cd mini-rag-chatbot
