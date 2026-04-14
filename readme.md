# DocuMind-Flask

**Author:** tanishq-boop

## Tech Stack
- **Backend:** Flask
- **PDF Extraction:** PyPDF2
- **Embeddings:** sentence‑transformers (all‑MiniLM‑L6‑v2)
- **Similarity:** Pure NumPy cosine similarity $\frac{A \cdot B}{\|A\| \|B\|}$
- **LLM (optional):** Google Gemini API
- **Containerisation:** Docker (python:3.11‑slim)

## Overview
DocuMind‑Flask is a lightweight Retrieval‑Augmented Generation (RAG) system that allows you to upload PDF documents, automatically extracts and embeds their content, and answers natural‑language queries by retrieving the most relevant passages.

## Usage
```bash
# Install dependencies
pip install -r requirements.txt

# Run the Flask server
python app.py
# Or with gunicorn for production
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

## API Endpoints
- `POST /upload` – multipart/form‑data with a `file` field containing a PDF. Returns number of pages and chunks stored.
- `POST /ask` – JSON body `{ "query": "your question", "top_k": 3 }`. Returns top‑k relevant passages with similarity scores.

## Similarity Formula
The core similarity metric is cosine similarity computed with pure NumPy:
```
similarity = (A @ B.T) / (||A|| * ||B||)
```
where `A` is the query embedding and `B` are the document embeddings.
