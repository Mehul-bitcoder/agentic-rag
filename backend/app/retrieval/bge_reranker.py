from __future__ import annotations

import os
from typing import List, Sequence, Tuple, Optional
from pathlib import Path
import logging

from sentence_transformers import CrossEncoder


class BGEReranker:
    """Cross-encoder reranker with optional ONNX backend.

    Backends:
    - transformers (default): uses SentenceTransformers CrossEncoder
    - onnx: loads an ONNX exported sequence classification model via onnxruntime

    Configure via environment variables (optional):
    - BGE_RERANKER_BACKEND: "onnx" | "transformers" (default)
    - BGE_ONNX_PATH: local directory containing model.onnx and tokenizer files
    - BGE_RERANKER_MODEL: HF id or local path (used for transformers backend if provided)
    - BGE_RERANKER_BATCH: integer batch size (default 16 for ONNX; CrossEncoder uses its own)
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        device: Optional[str] = None,
        backend: Optional[str] = None,
        onnx_path: Optional[str] = None,
        batch_size: Optional[int] = None,
    ) -> None:
        logger = logging.getLogger("bge_reranker")
        # Prefer explicit arg, then env, then environment-aware default
        explicit_or_env = backend or os.getenv("BGE_RERANKER_BACKEND")
        if explicit_or_env:
            self._backend = explicit_or_env.lower()
        else:
            try:
                # Default to ONNX in production, transformers elsewhere
                from app.config import (
                    get_settings,
                )  # local import to avoid import cycles at module load

                env = (get_settings().environment or "dev").lower()
                self._backend = "onnx" if env == "prod" else "transformers"
            except Exception:
                self._backend = "transformers"
        self._batch_size = int(os.getenv("BGE_RERANKER_BATCH", str(batch_size or 16)))
        # Prefer explicit args, then env overrides, then default to local models folder
        # Default local path: backend/models/bge-reranker-large
        backend_dir = Path(__file__).resolve().parents[2]
        default_local_dir = backend_dir / "models" / "bge-reranker-large"

        self._onnx_path = onnx_path or os.getenv("BGE_ONNX_PATH")
        if not self._onnx_path and default_local_dir.exists():
            # If ONNX file or tokenizer files exist locally, prefer this offline directory
            self._onnx_path = str(default_local_dir)

        self._model_name = os.getenv("BGE_RERANKER_MODEL", model_name)
        if self._model_name == model_name and default_local_dir.exists():
            # Override HF id with local directory to ensure offline load for transformers backend
            self._model_name = str(default_local_dir)

        # Reduce log noise: only log after successful load

        if self._backend == "onnx":
            # Lazy import to avoid hard dep when unused
            try:
                import onnxruntime as ort  # type: ignore
                from transformers import AutoTokenizer  # type: ignore
            except Exception as exc:  # pragma: no cover
                raise RuntimeError(
                    "onnxruntime and transformers are required for ONNX reranker."
                ) from exc

            model_dir = self._onnx_path or self._model_name
            model_file = os.path.join(model_dir, "model.onnx")
            if not os.path.exists(model_file):
                # Allow pointing directly to an onnx file
                if os.path.isdir(model_dir):
                    raise RuntimeError(
                        f"ONNX model not found at {model_file}. Ensure you've exported/downloaded the model."
                    )
                else:
                    model_file = model_dir  # assume direct path to .onnx
                    model_dir = os.path.dirname(model_file)  # extract directory for tokenizer

            sess_opts = ort.SessionOptions()
            # Modest thread settings to reduce memory spikes on Windows
            sess_opts.intra_op_num_threads = 4
            sess_opts.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
            self._ort_sess = ort.InferenceSession(
                model_file, sess_options=sess_opts, providers=providers
            )
            self._ort_out = self._ort_sess.get_outputs()[0].name
            self._tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
            self._ce = None
            logger.info("BGE reranker loaded successfully (backend=onnx)")
        else:
            # Transformers CrossEncoder path
            self._ce = CrossEncoder(self._model_name, device=device)
            self._ort_sess = None
            self._tokenizer = None
            logger.info("BGE reranker loaded successfully (backend=transformers)")

    def rerank(self, query: str, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        pairs: List[Tuple[str, str]] = [(query, t) for t in texts]

        if self._backend == "onnx":
            # Tokenize pairs into sentence pair inputs
            import numpy as np  # type: ignore

            enc = self._tokenizer(
                [q for q, _ in pairs],
                [t for _, t in pairs],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np",
            )
            input_feed = {k: v.astype(np.int64) for k, v in enc.items()}

            # Batch to limit peak memory
            scores: List[float] = []
            bs = max(1, self._batch_size)
            for start in range(0, len(texts), bs):
                end = min(start + bs, len(texts))
                feed = {k: v[start:end] for k, v in input_feed.items()}
                logits = self._ort_sess.run([self._ort_out], feed)[0]
                # Assume single logit or first class
                if logits.shape[-1] == 1:
                    batch_scores = logits.squeeze(-1).tolist()
                else:
                    # Take positive class logit
                    batch_scores = logits[:, 1].tolist()
                scores.extend([float(s) for s in batch_scores])
            return scores
        else:
            scores = self._ce.predict(pairs).tolist()
            return [float(s) for s in scores]
