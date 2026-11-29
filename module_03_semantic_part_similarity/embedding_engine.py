"""Local sentence-transformer embedding engine."""

import numpy as np
from sentence_transformers import SentenceTransformer

from module_03_semantic_part_similarity.config import BATCH_SIZE, EMBEDDING_MODEL_NAME


class EmbeddingEngine:
    """Wraps a local SentenceTransformer model for normalized float32 embeddings."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(
        self,
        texts: list[str],
        batch_size: int = BATCH_SIZE,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(embeddings, dtype=np.float32)

