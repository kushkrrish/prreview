"""backend/services/embedding_strategies.py

100% Voyage AI embedding service (`voyage-code-4`) tailored to Voyage rate limits:
- Zero cross-model fallback (prevents mixing incompatible vector spaces in pgvector)
- Sliding-window RPM + TPM limiter (defaults to 3 RPM / 10,000 TPM; configurable via settings)
- Token-aware sub-batching (`<= 128` items and `<= 90%` of TPM per request)
- Model-scoped SHA-256 cache (hits ONLY when model + dimensions + input_type match)
- Exponential backoff with jitter + `Retry-After` header support on HTTP 429 / 5xx
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
import hashlib
import logging
import random
import time
from typing import Literal, Sequence

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models import CodeChunk
from backend.settings import settings

logger = logging.getLogger(__name__)

InputType = Literal["document", "query"]

MAX_VOYAGE_BATCH_ITEMS = 128


def _estimate_tokens(text: str) -> int:
    """Conservative token estimate (~3.2 chars/token for dense source code)."""
    return max(1, (len(text) + 2) // 3)


class _ModelScopedEmbeddingCache:
    """In-memory LRU cache keyed strictly by (model, dimensions, input_type, sha256(text))."""

    def __init__(self, max_entries: int = 4096) -> None:
        self._max_entries = max_entries
        self._store: OrderedDict[tuple[str, int, str, str], list[float]] = OrderedDict()

    @staticmethod
    def _digest(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(
        self, model: str, dimensions: int, input_type: InputType, text: str
    ) -> list[float] | None:
        key = (model, dimensions, input_type, self._digest(text))
        vec = self._store.get(key)
        if vec is not None:
            self._store.move_to_end(key)
        return vec

    def put(
        self, model: str, dimensions: int, input_type: InputType, text: str, vector: list[float]
    ) -> None:
        key = (model, dimensions, input_type, self._digest(text))
        self._store[key] = vector
        self._store.move_to_end(key)
        while len(self._store) > self._max_entries:
            self._store.popitem(last=False)


class _SlidingWindowRateLimiter:
    """Enforces Voyage's per-minute RPM and TPM ceilings across concurrent coroutines."""

    def __init__(self, rpm: int, tpm: int, window_sec: float = 61.0) -> None:
        self.rpm = max(1, rpm)
        self.tpm = max(1000, tpm)
        self.window_sec = window_sec
        self._lock = asyncio.Lock()
        self._history: deque[tuple[float, int]] = deque()  # (monotonic_ts, tokens)

    async def acquire(self, tokens: int) -> None:
        tokens = min(tokens, self.tpm)
        while True:
            async with self._lock:
                now = time.monotonic()
                cutoff = now - self.window_sec
                while self._history and self._history[0][0] <= cutoff:
                    self._history.popleft()

                used_reqs = len(self._history)
                used_tokens = sum(t for _, t in self._history)

                if used_reqs < self.rpm and (used_tokens + tokens) <= self.tpm:
                    self._history.append((now, tokens))
                    return

                # Compute exact wait until oldest entry expires from the 60s window
                oldest_ts = self._history[0][0]
                wait_for = max(0.25, (oldest_ts + self.window_sec) - now + 0.15)

            logger.info(
                "Voyage rate-limit pacing: waiting %.1fs (used %d/%d RPM, %d/%d TPM)",
                wait_for,
                used_reqs,
                self.rpm,
                used_tokens,
                self.tpm,
            )
            await asyncio.sleep(wait_for)


class VoyageEmbeddingService:
    """
    Voyage-only embedding service (`voyage-code-4`).
    Exposes `get_embedding` and `get_embeddings_batch` for drop-in compatibility.
    """

    def __init__(self) -> None:
        api_key = getattr(settings, "VOYAGE_API_KEY", None)
        if not api_key:
            raise RuntimeError("VOYAGE_API_KEY is required in settings (fallback disabled).")

        self._api_key: str = api_key
        self._model: str = getattr(settings, "VOYAGE_EMBEDDING_MODEL", "voyage-code-4")
        self._dimensions: int = int(settings.EMBEDDING_DIMENSIONS)
        self._endpoint = "https://api.voyageai.com/v1/embeddings"

        # Default to your project's current 3 RPM / 10,000 TPM limits; override in .env when upgraded
        self._rpm: int = int(getattr(settings, "VOYAGE_RPM_LIMIT", 3))
        self._tpm: int = int(getattr(settings, "VOYAGE_TPM_LIMIT", 10_000))
        self._max_retries: int = int(getattr(settings, "VOYAGE_MAX_RETRIES", 6))

        self._cache = _ModelScopedEmbeddingCache(max_entries=4096)
        self._limiter = _SlidingWindowRateLimiter(rpm=self._rpm, tpm=self._tpm)
        self._client = httpx.AsyncClient(
            timeout=60.0,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )

    @property
    def model_name(self) -> str:
        return self._model

    async def get_embedding(
        self,
        text: str,
        input_type: InputType = "document",
        *,
        session: AsyncSession | None = None,
    ) -> list[float]:
        vectors = await self.get_embeddings_batch([text], input_type=input_type, session=session)
        return vectors[0]

    async def get_embeddings_batch(
        self,
        texts: Sequence[str],
        input_type: InputType = "document",
        *,
        session: AsyncSession | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        # 1. Model-scoped in-memory cache lookup
        for idx, text in enumerate(texts):
            cached = self._cache.get(self._model, self._dimensions, input_type, text)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        # 2. Model-scoped PostgreSQL cache lookup (only if same model & dimensions)
        if missing_texts and input_type == "document" and session is not None:
            db_hits = await self._lookup_db_cache(session, missing_texts)
            still_missing_idx: list[int] = []
            still_missing_txt: list[str] = []
            for idx, text in zip(missing_indices, missing_texts):
                vec = db_hits.get(text)
                if vec is not None:
                    self._cache.put(self._model, self._dimensions, input_type, text, vec)
                    results[idx] = vec
                else:
                    still_missing_idx.append(idx)
                    still_missing_txt.append(text)
            missing_indices = still_missing_idx
            missing_texts = still_missing_txt

        # 3. Split uncached texts into token-safe sub-batches (<= 128 items & <= 85% TPM)
        if missing_texts:
            for batch_indices, batch_texts, batch_tokens in self._build_token_safe_batches(
                missing_indices, missing_texts
            ):
                vectors = await self._post_with_retry(
                    texts=batch_texts,
                    input_type=input_type,
                    estimated_tokens=batch_tokens,
                )
                for idx, text, vec in zip(batch_indices, batch_texts, vectors):
                    self._cache.put(self._model, self._dimensions, input_type, text, vec)
                    results[idx] = vec

        return [v for v in results if v is not None]

    def _build_token_safe_batches(
        self, indices: list[int], texts: list[str]
    ) -> list[tuple[list[int], list[str], int]]:
        """Groups texts so each API call stays under MAX_VOYAGE_BATCH_ITEMS and 85% of TPM."""
        token_cap = max(1000, int(self._tpm * 0.85))
        batches: list[tuple[list[int], list[str], int]] = []

        cur_idx: list[int] = []
        cur_txt: list[str] = []
        cur_tok = 0

        for idx, text in zip(indices, texts):
            tok = _estimate_tokens(text)
            if cur_txt and (len(cur_txt) >= MAX_VOYAGE_BATCH_ITEMS or (cur_tok + tok) > token_cap):
                batches.append((cur_idx, cur_txt, cur_tok))
                cur_idx, cur_txt, cur_tok = [], [], 0
            cur_idx.append(idx)
            cur_txt.append(text)
            cur_tok += tok

        if cur_txt:
            batches.append((cur_idx, cur_txt, cur_tok))
        return batches

    async def _lookup_db_cache(
        self, session: AsyncSession, texts: Sequence[str]
    ) -> dict[str, list[float]]:
        """Cache hit ONLY if stored vector was generated by the exact same model & dimension."""
        unique_texts = list(set(texts))
        stmt = (
            select(CodeChunk.chunk_text, CodeChunk.embedding)
            .where(
                CodeChunk.chunk_text.in_(unique_texts),
                CodeChunk.embedding_model == self._model,
                CodeChunk.embedding_dimensions == self._dimensions,
                CodeChunk.embedding.is_not(None),
            )
            .limit(len(unique_texts))
        )
        rows = (await session.execute(stmt)).all()
        hits: dict[str, list[float]] = {}
        for chunk_text, emb in rows:
            if emb is not None and chunk_text not in hits:
                hits[chunk_text] = list(emb)
        if hits:
            logger.info(
                "Voyage DB cache hit: reused %d/%d embedding(s) for model=%s dim=%d",
                len(hits),
                len(unique_texts),
                self._model,
                self._dimensions,
            )
        return hits

    async def _post_with_retry(
        self,
        *,
        texts: list[str],
        input_type: InputType,
        estimated_tokens: int,
    ) -> list[list[float]]:
        payload = {
            "input": texts,
            "model": self._model,
            "input_type": input_type,
            "output_dimension": self._dimensions,
            "truncation": True,
        }

        for attempt in range(self._max_retries + 1):
            await self._limiter.acquire(estimated_tokens)
            try:
                response = await self._client.post(self._endpoint, json=payload)
            except httpx.RequestError as exc:
                if attempt >= self._max_retries:
                    raise RuntimeError(f"Voyage network error after retries: {exc}") from exc
                delay = self._backoff_seconds(attempt, retry_after=None)
                logger.warning("Voyage network error (%s); retrying in %.1fs", exc, delay)
                await asyncio.sleep(delay)
                continue

            if response.status_code == 200:
                data = response.json()["data"]
                ordered = sorted(data, key=lambda item: item["index"])
                return [item["embedding"] for item in ordered]

            if response.status_code in (429, 500, 502, 503, 504):
                if attempt >= self._max_retries:
                    response.raise_for_status()
                retry_after = response.headers.get("Retry-After")
                delay = self._backoff_seconds(attempt, retry_after=retry_after)
                logger.warning(
                    "Voyage HTTP %d (attempt %d/%d); backing off %.1fs",
                    response.status_code,
                    attempt + 1,
                    self._max_retries,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            response.raise_for_status()

        raise RuntimeError("Voyage retry loop exhausted unexpectedly.")

    @staticmethod
    def _backoff_seconds(attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                parsed = float(retry_after)
                if parsed > 0:
                    return min(65.0, parsed + random.uniform(0.2, 0.8))
            except ValueError:
                pass
        # Exponential backoff starting around 2s -> 4s -> 8s -> 16s -> 32s (capped at 62s)
        return min(62.0, (2.0 * (2 ** attempt)) + random.uniform(0.2, 1.0))


embedding_service = VoyageEmbeddingService()