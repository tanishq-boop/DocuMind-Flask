import io
import logging
from typing import Any, Dict, List, Tuple

import numpy as np
from PyPDF2 import PdfReader

logger = logging.getLogger(__name__)

class RAGEngine:
    """Engine handling PDF ingestion, embedding, and similarity search."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = None
        self.chunks: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.chunk_size = 500
        logger.info("RAGEngine initialized with model %s", model_name)

    def _get_model(self):
        """Lazily import and initialize the embedding model."""
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run `pip install -r requirements.txt`."
                ) from exc

            self.model = SentenceTransformer(self.model_name)
            logger.info("Embedding model %s loaded", self.model_name)

        return self.model

    def ingest_pdf(self, pdf_bytes: bytes) -> Tuple[int, int]:
        """Extract text from a PDF, chunk it, embed, and store.

        Returns:
            num_pages: Number of pages processed.
            num_chunks: Number of text chunks stored.
        """
        reader = PdfReader(io.BytesIO(pdf_bytes))
        num_pages = len(reader.pages)
        full_text = "".join(page.extract_text() or "" for page in reader.pages)
        chunks = self._chunk_text(full_text)
        if not chunks:
            raise ValueError("No extractable text was found in the uploaded PDF.")

        embeddings = self._get_model().encode(
            chunks,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        self.chunks.extend(chunks)
        self.embeddings.extend([np.array(vec) for vec in embeddings])
        logger.info("Ingested PDF: %d pages, %d chunks", num_pages, len(chunks))
        return num_pages, len(chunks)

    def _chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping windows of `self.chunk_size` characters.
        Overlap of 50 characters to preserve context.
        """
        chunks: List[str] = []
        step = self.chunk_size - 50
        for start in range(0, len(text), step):
            chunk = text[start:start + self.chunk_size]
            if chunk.strip():
                chunks.append(chunk.strip())
        return chunks

    @staticmethod
    def calculate_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
        """Return cosine similarity between a query vector and each document vector.
        Uses pure NumPy dot product and norms.
        """
        # Ensure 2‑D arrays for broadcasting
        if query_vector.ndim == 1:
            query_vector = query_vector[np.newaxis, :]
        # Normalize vectors
        query_norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
        doc_norm = np.linalg.norm(doc_vectors, axis=1, keepdims=True)
        # Avoid division by zero
        query_norm = np.where(query_norm == 0, 1e-10, query_norm)
        doc_norm = np.where(doc_norm == 0, 1e-10, doc_norm)
        # Cosine similarity
        similarity = (query_vector @ doc_vectors.T) / (query_norm * doc_norm.T)
        return similarity.squeeze()

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Embed the query, compute similarity, and return top‑k chunks.
        Returns a list of dictionaries with `chunk` and `score`.
        """
        if not self.chunks:
            logger.warning("Search called with empty knowledge base")
            return []
        query_vec = self._get_model().encode(
            [query],
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        doc_matrix = np.stack(self.embeddings)
        sims = self.calculate_similarity(query_vec, doc_matrix)
        effective_top_k = max(1, min(top_k, len(self.chunks)))
        top_indices = np.argsort(sims)[::-1][:effective_top_k]
        results = []
        for idx in top_indices:
            results.append({"chunk": self.chunks[idx], "score": float(sims[idx])})
        return results

    def generate_answer(self, query: str, context_chunks: List[str]) -> str:
        """Call Google Gemini API to generate an answer based on context chunks.
        Tries a chain of models from most-quota-generous to least, to handle
        free-tier rate limits gracefully.
        """
        if not context_chunks:
            return "No indexed document content is available yet. Upload a PDF before asking questions."

        import os
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return "Please set the GEMINI_API_KEY environment variable to enable the LLM."

        # Fallback chain ordered by free-tier generosity
        # gemini-1.5-flash → 1,500 RPD free
        # gemini-1.5-flash-8b → 1,500 RPD free (lighter model)
        # gemini-2.0-flash-lite → 1,500 RPD free
        MODEL_CHAIN = [
            "gemini-1.5-flash",
            "gemini-1.5-flash-8b",
            "gemini-2.0-flash-lite",
        ]

        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            context = "\n\n".join(context_chunks)
            prompt = (
                f"Answer the following query using ONLY the provided context.\n\n"
                f"Context:\n{context}\n\nQuery: {query}"
            )

            last_error: Exception | None = None
            for model_name in MODEL_CHAIN:
                try:
                    logger.info("Trying Gemini model: %s", model_name)
                    response = client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                    )
                    return response.text
                except Exception as model_err:
                    err_str = str(model_err)
                    if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str or "quota" in err_str.lower():
                        logger.warning("Quota exhausted for %s, trying next model…", model_name)
                        last_error = model_err
                        continue
                    raise  # Non-quota error — propagate immediately

            # All models exhausted
            return (
                "⚠️ All Gemini free-tier quotas are currently exhausted for this API key. "
                "The retrieved source fragments above are still accurate — please read them directly. "
                "Quota resets every minute/day depending on limit type."
            )

        except Exception as e:
            logger.exception("Gemini API call failed")
            return f"Error communicating with Gemini: {str(e)}"

