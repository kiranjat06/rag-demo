# Local RAG Assistant

A local Retrieval-Augmented Generation (RAG) project built using LangChain, FAISS, HuggingFace embeddings, and Ollama.

This project allows users to ask questions from local PDF and TXT documents. If the answer is not found in the provided documents, the system can generate a response using a local Ollama LLM.

---

## Features

- Supports TXT files
- Supports PDF files
- Local vector database using FAISS
- Semantic search using embeddings
- Local LLM answer generation using Ollama
- Source metadata tracking
- Fallback to general LLM knowledge when context is not found

---

## Tech Stack

- Python
- LangChain
- FAISS
- HuggingFace Embeddings
- Ollama
- Llama 3.2
- PyPDF

---

## Project Pipeline

PDF/TXT files  
↓  
Chunking  
↓  
Embeddings  
↓  
FAISS Vector Database  
↓  
Retriever  
↓  
Ollama LLM  
↓  
Answer Generation

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Build vector database

```bash
python ingest.py
```

### 3. Run the RAG assistant

```bash
python rag_answer.py
```

---

## Example Questions

- What does the document say about LangChain?
- What are embeddings?
- What ingredients were bought from the grocery store?
- Who is Virat Kohli?

---

## Screenshots

Project screenshots are available inside the `screenshots` folder.

---

## Future Improvements

- Streamlit UI
- Conversational memory
- Better retrieval filtering
- Multi-document summarization
- Cloud deployment