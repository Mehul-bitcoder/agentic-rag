from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "intfloat/e5-large-v2"
    batch_size: int = 32
    normalize: bool = True


class EmbeddingModel:
    def __init__(self, config: Optional[EmbeddingConfig] = None) -> None:
        self._cfg = config or EmbeddingConfig()
        self._model = SentenceTransformer(self._cfg.model_name)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(
            list(texts),
            batch_size=self._cfg.batch_size,
            show_progress_bar=True,
            normalize_embeddings=self._cfg.normalize,
        )
        if isinstance(embeddings, np.ndarray):
            return embeddings.astype(np.float32).tolist()
        return [list(map(float, vec)) for vec in embeddings]
