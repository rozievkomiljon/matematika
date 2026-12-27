"""Auto Free-First OpenRouter Vision Model Router.

Discovers free ``image -> text`` models from OpenRouter's ``/api/v1/models``
catalog (cached for ``OCR_FREE_DISCOVERY_TTL_SEC``, default 6 hours), ranks
them by vision/OCR capability + structured output support + context window +
live health (latency & error rate), and enforces exponential cooldowns on
failing/rate-limited models so paid models (e.g. DeepSeek) remain a strict
last-resort fallback.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

DEFAULT_OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
COOLDOWN_STEPS_SEC: tuple[float, ...] = (60.0, 180.0, 600.0)

_EXCLUDED_TOKENS_RE = re.compile(
    r"(?:^|[-_/:.])"
    r"(?:decision|whisper|tts|stt|asr|speech|transcribe|voice|moderation|guard|"
    r"embed|embedding|rerank|classifier|judge|audio-only)"
    r"(?:$|[-_/:.])",
    re.IGNORECASE,
)
_VL_TOKEN_RE = re.compile(r"(?:^|[-_/:.])vl(?:$|[-_/:.])", re.IGNORECASE)
_PARAM_B_RE = re.compile(r"(\d+(?:\.\d+)?)b(?:$|[-_/:.])", re.IGNORECASE)


def _is_zero_price(value: Any) -> bool:
    """Return True only when a pricing value explicitly represents zero."""
    if value is None or isinstance(value, bool):
        return False
    text = str(value).strip()
    if not text:
        return False
    try:
        return float(text) == 0.0
    except ValueError:
        return False


def parse_seed_models(raw: str | None = None) -> list[str]:
    """Parse comma-separated seed model IDs preserving order and uniqueness."""
    source = settings.OCR_FREE_SEED_MODELS if raw is None else raw
    seen: set[str] = set()
    result: list[str] = []
    for part in (source or "").split(","):
        mid = part.strip()
        if mid and mid not in seen:
            seen.add(mid)
            result.append(mid)
    return result


def is_openrouter_base_url(base_url: str | None) -> bool:
    """Return True when ``base_url`` targets OpenRouter."""
    return "openrouter.ai" in (base_url or "").lower()


def resolve_models_url(api_base_url: str | None = None) -> str:
    """Build OpenRouter ``/models`` URL from an API base URL."""
    base = (api_base_url or "").strip().rstrip("/")
    if not base or not is_openrouter_base_url(base):
        return DEFAULT_OPENROUTER_MODELS_URL
    if base.endswith("/models"):
        return base
    return f"{base}/models"


@dataclass
class DiscoveredModel:
    """Metadata and static capability score for a free Vision model."""

    model_id: str
    name: str = ""
    context_length: int = 0
    modality: str = ""
    input_modalities: tuple[str, ...] = ()
    output_modalities: tuple[str, ...] = ()
    supported_parameters: tuple[str, ...] = ()
    base_score: float = 0.0
    from_seed: bool = False


@dataclass
class ModelHealth:
    """Rolling live health statistics for one model."""

    successes: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    avg_latency_ms: float = 0.0
    cooldown_until: float = 0.0
    last_error: str = ""
    last_status_code: int | None = None
    last_updated_at: float = field(default=0.0)


def is_free_vision_model(entry: dict[str, Any]) -> bool:
    """Filter strictly for free ``image -> text`` OpenRouter models.

    Requirements:
    * Model ID ends with ``:free`` (skip rolling ``~`` aliases).
    * ``pricing.prompt == "0"`` and ``pricing.completion == "0"`` (and
      ``pricing.image == "0"`` if explicitly set).
    * Accepts image input and emits text output.
    * Excludes decision / guard / embedding / audio-only models.
    """
    if not isinstance(entry, dict):
        return False

    model_id = str(entry.get("id") or "").strip()
    if not model_id or not model_id.lower().endswith(":free"):
        return False
    if model_id.startswith("~"):
        return False

    pricing = entry.get("pricing")
    if not isinstance(pricing, dict):
        return False
    if not (_is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))):
        return False
    if (
        "image" in pricing
        and pricing.get("image") is not None
        and not _is_zero_price(pricing.get("image"))
    ):
        return False

    arch = entry.get("architecture")
    if not isinstance(arch, dict):
        return False

    in_mods = {str(m).strip().lower() for m in (arch.get("input_modalities") or []) if m}
    out_mods = {str(m).strip().lower() for m in (arch.get("output_modalities") or []) if m}
    modality = str(arch.get("modality") or "").strip().lower()

    if "->" in modality:
        lhs, rhs = modality.split("->", 1)
        has_image_in = ("image" in in_mods) or ("image" in lhs)
        has_text_out = ("text" in out_mods) or ("text" in rhs)
    else:
        has_image_in = "image" in in_mods
        has_text_out = "text" in out_mods

    if not (has_image_in and has_text_out):
        return False

    # Reject decision/audio-only/moderation/embedding/classifier models.
    if _EXCLUDED_TOKENS_RE.search(model_id):
        return False
    return not (
        "audio" in model_id.lower()
        and not any(tok in model_id.lower() for tok in ("omni", "vision", "ocr", "vl"))
    )


def score_vision_model(entry: dict[str, Any]) -> float:
    """Compute static OCR/vision capability score for ranking candidates."""
    model_id = str(entry.get("id") or "").strip().lower()
    name = str(entry.get("name") or "").strip().lower()
    desc = str(entry.get("description") or "").strip().lower()
    combined = f"{model_id} {name}"
    supported = {
        str(p).strip().lower() for p in (entry.get("supported_parameters") or []) if p
    }
    try:
        ctx = int(entry.get("context_length") or 0)
    except (TypeError, ValueError):
        ctx = 0

    score = 0.0

    # Preferred model families / vision OCR specializations
    if "nemotron-3.5-super-vl" in model_id:
        score += 40.0
    if "gemma-4" in model_id:
        score += 28.0
    if _VL_TOKEN_RE.search(model_id):
        score += 25.0
    if "ocr" in combined or " ocr " in f" {desc} ":
        score += 25.0
    if "document" in combined or "document understanding" in desc or "documents" in desc:
        score += 20.0
    if "vision" in combined or "vision" in desc:
        score += 20.0
    if "omni" in combined:
        score += 15.0

    # Structured output / JSON mode reliability
    if "structured_outputs" in supported:
        score += 25.0
    if "response_format" in supported:
        score += 10.0

    # Large context window (capped at 1M -> +20 pts)
    if ctx > 0:
        score += min(ctx, 1_000_000) / 1_000_000.0 * 20.0

    # Tiny tie-breaker favoring larger parameter variants (e.g. 31b > 26b)
    m_param = _PARAM_B_RE.search(model_id)
    if m_param:
        try:
            score += min(float(m_param.group(1)), 200.0) * 0.05
        except ValueError:
            pass

    return round(score, 3)


def _model_from_entry(entry: dict[str, Any]) -> DiscoveredModel:
    arch = entry.get("architecture") or {}
    try:
        ctx = int(entry.get("context_length") or 0)
    except (TypeError, ValueError):
        ctx = 0
    return DiscoveredModel(
        model_id=str(entry.get("id") or "").strip(),
        name=str(entry.get("name") or "").strip(),
        context_length=ctx,
        modality=str(arch.get("modality") or "").strip(),
        input_modalities=tuple(str(m) for m in (arch.get("input_modalities") or [])),
        output_modalities=tuple(str(m) for m in (arch.get("output_modalities") or [])),
        supported_parameters=tuple(str(p) for p in (entry.get("supported_parameters") or [])),
        base_score=score_vision_model(entry),
        from_seed=False,
    )


def _seed_model_objects(seed_ids: list[str]) -> list[DiscoveredModel]:
    models: list[DiscoveredModel] = []
    total = len(seed_ids)
    for idx, mid in enumerate(seed_ids):
        # Preserve seed ordering as gentle baseline tie-breaker + keyword score
        base = score_vision_model({"id": mid, "name": mid, "context_length": 0})
        models.append(
            DiscoveredModel(
                model_id=mid,
                name=mid,
                base_score=round(base + (total - idx) * 0.1, 3),
                from_seed=True,
            )
        )
    return models


class FreeVisionModelRouter:
    """Thread/async-safe discovery, ranking, and health tracker for free vision models."""

    def __init__(
        self,
        *,
        models_url: str | None = None,
        api_key: str | None = None,
        ttl_sec: int | None = None,
        max_candidates: int | None = None,
        seed_models: list[str] | tuple[str, ...] | None = None,
        fetch_timeout_sec: float = 15.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.models_url = models_url or resolve_models_url(settings.OCR_API_BASE_URL)
        self.api_key = api_key if api_key is not None else settings.OCR_API_KEY
        self.ttl_sec = (
            int(settings.OCR_FREE_DISCOVERY_TTL_SEC) if ttl_sec is None else int(ttl_sec)
        )
        self.max_candidates = (
            max(1, int(settings.OCR_FREE_MAX_CANDIDATES))
            if max_candidates is None
            else max(1, int(max_candidates))
        )
        self.seed_models = (
            list(seed_models) if seed_models is not None else parse_seed_models()
        )
        self.fetch_timeout_sec = float(fetch_timeout_sec)
        self._clock = clock or time.monotonic

        self._cached_models: list[DiscoveredModel] = []
        self._last_fetch_at: float | None = None
        self._last_source: str = "uninitialized"
        self._health: dict[str, ModelHealth] = {}
        self._lock = asyncio.Lock()

    def _now(self) -> float:
        return float(self._clock())

    def _is_cache_valid(self) -> bool:
        if not self._cached_models or self._last_fetch_at is None:
            return False
        return (self._now() - self._last_fetch_at) < self.ttl_sec

    async def discover_models(self, *, force: bool = False) -> list[DiscoveredModel]:
        """Return cached free vision models, refreshing from OpenRouter if TTL expired."""
        if not force and self._is_cache_valid():
            return list(self._cached_models)

        async with self._lock:
            if not force and self._is_cache_valid():
                return list(self._cached_models)

            headers: dict[str, str] = {"Accept": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            discovered: list[DiscoveredModel] = []
            try:
                async with httpx.AsyncClient(timeout=self.fetch_timeout_sec) as client:
                    resp = await client.get(self.models_url, headers=headers)
                resp.raise_for_status()
                payload = resp.json()
                raw_data = payload.get("data") if isinstance(payload, dict) else []
                if isinstance(raw_data, list):
                    for entry in raw_data:
                        if is_free_vision_model(entry):
                            discovered.append(_model_from_entry(entry))
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "OpenRouter free vision discovery failed (%s); keeping %s",
                    exc,
                    "stale cache" if self._cached_models else "seed fallback",
                )
                if self._cached_models:
                    self._last_fetch_at = self._now()
                    return list(self._cached_models)
                self._cached_models = _seed_model_objects(self.seed_models)
                self._last_fetch_at = self._now()
                self._last_source = "seed_fallback"
                return list(self._cached_models)

            if not discovered:
                logger.warning(
                    "OpenRouter discovery returned 0 free vision models; using %s",
                    "stale cache" if self._cached_models else "seed fallback",
                )
                if self._cached_models:
                    self._last_fetch_at = self._now()
                    return list(self._cached_models)
                self._cached_models = _seed_model_objects(self.seed_models)
                self._last_fetch_at = self._now()
                self._last_source = "seed_fallback"
                return list(self._cached_models)

            discovered.sort(key=lambda m: (-m.base_score, -m.context_length, m.model_id))
            self._cached_models = discovered
            self._last_fetch_at = self._now()
            self._last_source = "openrouter_live"
            logger.info(
                "Discovered %d free vision model(s); top=%s",
                len(discovered),
                ", ".join(m.model_id for m in discovered[:5]),
            )
            return list(self._cached_models)

    def _health_score_delta(self, model_id: str) -> float:
        h = self._health.get(model_id)
        if h is None:
            return 0.0
        delta = 0.0
        # Penalize recent failures
        if h.consecutive_failures > 0:
            delta -= min(h.consecutive_failures * 15.0, 60.0)
        total = h.successes + h.failures
        if total >= 3:
            fail_ratio = h.failures / total
            delta -= fail_ratio * 20.0
        # Reward low latency / penalize sluggish responses
        if h.avg_latency_ms > 0.0:
            delta += max(-15.0, min(15.0, (5000.0 - h.avg_latency_ms) / 500.0))
        return round(delta, 3)

    def is_in_cooldown(self, model_id: str) -> bool:
        h = self._health.get(model_id)
        return h is not None and h.cooldown_until > self._now()

    async def get_candidates(
        self,
        *,
        limit: int | None = None,
        force_refresh: bool = False,
    ) -> list[str]:
        """Return ordered healthy free vision model IDs (excluding models in cooldown)."""
        models = await self.discover_models(force=force_refresh)
        now = self._now()
        healthy: list[tuple[float, int, str]] = []
        for m in models:
            h = self._health.get(m.model_id)
            if h is not None and h.cooldown_until > now:
                continue
            eff_score = m.base_score + self._health_score_delta(m.model_id)
            healthy.append((eff_score, m.context_length, m.model_id))

        healthy.sort(key=lambda item: (-item[0], -item[1], item[2]))
        cap = self.max_candidates if limit is None else max(0, int(limit))
        return [mid for _, _, mid in healthy[:cap]]

    def record_success(self, model_id: str, latency_ms: float) -> None:
        """Record a successful OCR call and clear any consecutive failure penalty."""
        now = self._now()
        h = self._health.setdefault(model_id, ModelHealth())
        h.successes += 1
        h.consecutive_failures = 0
        h.cooldown_until = 0.0
        h.last_error = ""
        h.last_status_code = 200
        h.last_updated_at = now
        lat = max(0.0, float(latency_ms))
        if h.avg_latency_ms <= 0.0:
            h.avg_latency_ms = lat
        else:
            h.avg_latency_ms = h.avg_latency_ms * 0.7 + lat * 0.3

    def record_failure(
        self,
        model_id: str,
        *,
        status_code: int | None = None,
        reason: str = "",
        min_cooldown_sec: float = 0.0,
    ) -> float:
        """Record a failed or low-quality OCR response and apply exponential cooldown.

        Cooldown steps: ``60s -> 180s -> 600s`` (raised to ``min_cooldown_sec``
        e.g. ``180s`` on hard request timeouts so hung models do not stall batches).
        """
        now = self._now()
        h = self._health.setdefault(model_id, ModelHealth())
        h.failures += 1
        h.consecutive_failures += 1
        step_idx = min(h.consecutive_failures - 1, len(COOLDOWN_STEPS_SEC) - 1)
        cooldown_sec = max(COOLDOWN_STEPS_SEC[step_idx], float(min_cooldown_sec or 0.0))
        h.cooldown_until = now + cooldown_sec
        h.last_error = (reason or "")[:200]
        h.last_status_code = status_code
        h.last_updated_at = now
        return cooldown_sec

    def reset_cache(self) -> None:
        """Clear cached discovery list and health counters."""
        self._cached_models = []
        self._last_fetch_at = None
        self._last_source = "uninitialized"
        self._health.clear()

    def get_status_snapshot(self) -> dict[str, Any]:
        """Return diagnostic snapshot (no secrets) for health reports & smoke tests."""
        now = self._now()
        ranked = []
        for m in self._cached_models:
            h = self._health.get(m.model_id)
            cd_rem = max(0.0, (h.cooldown_until - now)) if h else 0.0
            ranked.append(
                {
                    "model_id": m.model_id,
                    "base_score": m.base_score,
                    "effective_score": round(
                        m.base_score + self._health_score_delta(m.model_id), 3
                    ),
                    "context_length": m.context_length,
                    "modality": m.modality,
                    "structured_outputs": "structured_outputs" in m.supported_parameters,
                    "successes": h.successes if h else 0,
                    "failures": h.failures if h else 0,
                    "avg_latency_ms": round(h.avg_latency_ms, 1) if h else 0.0,
                    "cooldown_remaining_sec": round(cd_rem, 1),
                    "from_seed": m.from_seed,
                }
            )
        ranked.sort(key=lambda r: (-r["effective_score"], -r["context_length"], r["model_id"]))
        return {
            "source": self._last_source,
            "discovered_count": len(self._cached_models),
            "top_models": ranked[: self.max_candidates],
        }


# Process-wide default router shared across OCR calls for 6-hour caching & live health.
_default_router: FreeVisionModelRouter | None = None


def get_free_model_router() -> FreeVisionModelRouter:
    """Return the shared process-level ``FreeVisionModelRouter`` singleton."""
    global _default_router
    expected_url = resolve_models_url(settings.OCR_API_BASE_URL)
    if _default_router is None or _default_router.models_url != expected_url:
        _default_router = FreeVisionModelRouter(
            models_url=expected_url,
            api_key=settings.OCR_API_KEY,
        )
    else:
        _default_router.api_key = settings.OCR_API_KEY
        _default_router.ttl_sec = int(settings.OCR_FREE_DISCOVERY_TTL_SEC)
        _default_router.max_candidates = max(1, int(settings.OCR_FREE_MAX_CANDIDATES))
    return _default_router


def reset_default_router() -> None:
    """Reset the module-level router singleton (mainly for tests)."""
    global _default_router
    _default_router = None
