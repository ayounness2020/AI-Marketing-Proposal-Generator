"""Semantic embedding service backed by Sentence Transformers.

The model runs locally after its first download. FAISS indexes must be rebuilt
whenever the embedding model changes.
"""

from __future__ import annotations

import logging
from functools import cached_property

import numpy as np
from sentence_transformers import SentenceTransformer

import config

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Create normalized semantic embeddings for documents and user queries."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or config.EMBEDDING_MODEL
        logger.info("Embedding service configured: %s", self._model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    @cached_property
    def _model(self) -> SentenceTransformer:
        # Lazy loading avoids downloading/loading the model until embeddings are needed.
        logger.info("Loading semantic embedding model: %s", self._model_name)
        return SentenceTransformer(self._model_name, device="cpu")

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 8,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != config.EMBEDDING_DIMENSION:
            raise ValueError(
                f"Embedding model '{self._model_name}' returned shape {vectors.shape}; "
                f"expected (*, {config.EMBEDDING_DIMENSION}). Check EMBEDDING_MODEL and rebuild the index."
            )
        return vectors.tolist()

    def embed_text(self, text: str) -> list[float]:
        return self._encode([text])[0]

    def embed_chunks(self, texts: list[str]) -> list[list[float]]:
        logger.info("Embedding %d chunks with %s", len(texts), self._model_name)
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_text(text)
