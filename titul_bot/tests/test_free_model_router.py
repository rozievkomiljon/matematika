"""Tests for Auto Free-First OpenRouter Vision Model Router and OCR integration."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest

from app.config import settings
from app.services.free_model_router import (
    COOLDOWN_STEPS_SEC,
    FreeVisionModelRouter,
    is_free_vision_model,
    parse_seed_models,
    reset_default_router,
    score_vision_model,
)
from app.services.ocr_service import (
    OpenAICompatibleVisionOCR,
    _is_valid_header_result,
    _make_closed_validator,
    _make_open_validator,
)


def _model_entry(
    model_id: str,
    *,
    prompt_price: str = "0",
    completion_price: str = "0",
    image_price: str | None = None,
    modality: str = "text+image->text",
    input_modalities: list[str] | None = None,
    output_modalities: list[str] | None = None,
    context_length: int = 128_000,
    supported_parameters: list[str] | None = None,
    name: str = "",
    description: str = "",
) -> dict[str, Any]:
    pricing: dict[str, Any] = {
        "prompt": prompt_price,
        "completion": completion_price,
    }
    if image_price is not None:
        pricing["image"] = image_price
    if input_modalities is None:
        input_modalities = ["text", "image"] if "image" in modality.split("->")[0] else ["text"]
    if output_modalities is None:
        output_modalities = ["text"] if "text" in modality.split("->")[-1] else ["image"]
    return {
        "id": model_id,
        "name": name or model_id,
        "description": description,
        "pricing": pricing,
        "context_length": context_length,
        "architecture": {
            "modality": modality,
            "input_modalities": input_modalities,
            "output_modalities": output_modalities,
        },
        "supported_parameters": supported_parameters or [],
    }


def _fake_http_response(
    status_code: int,
    payload: dict[str, Any],
    *,
    url: str = "https://openrouter.ai/api/v1/chat/completions",
    text: str = "",
) -> httpx.Response:
    import json as _json

    content = text.encode("utf-8") if text else _json.dumps(payload).encode("utf-8")
    return httpx.Response(
        status_code,
        content=content,
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", url),
    )


def _ok_chat(content: str, url: str = "https://openrouter.ai/api/v1/chat/completions") -> httpx.Response:
    return _fake_http_response(
        200,
        {"choices": [{"message": {"content": content}}]},
        url=url,
    )


def test_filter_strictly_requires_free_zero_pricing_and_image_to_text():
    # Valid free vision models
    assert is_free_vision_model(_model_entry("nvidia/nemotron-3.5-super-vl:free")) is True
    assert is_free_vision_model(
        _model_entry(
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            modality="text+image+audio+video->text",
            input_modalities=["text", "image", "audio", "video"],
            output_modalities=["text"],
        )
    ) is True
    assert is_free_vision_model(
        _model_entry("vendor/doc-ocr:free", image_price="0")
    ) is True

    # Rejected: not :free
    assert is_free_vision_model(_model_entry("openai/gpt-4o-mini")) is False
    # Rejected: rolling ~ alias
    assert is_free_vision_model(_model_entry("~vendor/vl-latest:free")) is False
    # Rejected: non-zero prompt/completion/image pricing
    assert is_free_vision_model(_model_entry("a/b-vl:free", prompt_price="0.0001")) is False
    assert is_free_vision_model(_model_entry("a/b-vl:free", completion_price="0.0002")) is False
    assert is_free_vision_model(_model_entry("a/b-vl:free", image_price="0.001")) is False
    assert is_free_vision_model(_model_entry("a/b-vl:free", prompt_price="")) is False
    # Rejected: text-only or audio-only or image-generation output
    assert is_free_vision_model(
        _model_entry("a/text-only:free", modality="text->text", input_modalities=["text"])
    ) is False
    assert is_free_vision_model(
        _model_entry("a/audio-only:free", modality="audio->text", input_modalities=["audio"])
    ) is False
    assert is_free_vision_model(
        _model_entry("a/img-gen:free", modality="text+image->image", output_modalities=["image"])
    ) is False
    # Rejected: decision/guard/tts/whisper/embed/moderation
    for bad_id in (
        "vendor/decision-vl:free",
        "vendor/whisper-large:free",
        "vendor/tts-vision:free",
        "vendor/vision-guard:free",
        "vendor/ocr-moderation:free",
        "vendor/image-embed:free",
        "vendor/rerank-vl:free",
        "vendor/audio-chat:free",
    ):
        assert is_free_vision_model(_model_entry(bad_id)) is False, f"should reject {bad_id}"


def test_scoring_prioritizes_vl_ocr_structured_outputs_and_context():
    super_vl = _model_entry(
        "nvidia/nemotron-3.5-super-vl:free",
        context_length=1_000_000,
        supported_parameters=["structured_outputs", "response_format"],
    )
    doc_ocr = _model_entry(
        "newco/document-ocr-vision-7b:free",
        context_length=512_000,
        supported_parameters=["structured_outputs", "response_format"],
    )
    gemma4 = _model_entry(
        "google/gemma-4-26b-a4b-it:free",
        context_length=262_144,
        supported_parameters=["response_format"],
    )
    omni = _model_entry(
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        modality="text+image+audio+video->text",
        input_modalities=["text", "image", "audio", "video"],
        context_length=256_000,
    )
    assert score_vision_model(super_vl) > score_vision_model(gemma4)
    assert score_vision_model(doc_ocr) > score_vision_model(omni)
    assert score_vision_model(gemma4) > score_vision_model(omni)


@pytest.mark.asyncio
async def test_auto_discovery_caches_6h_and_picks_up_new_free_model(monkeypatch):
    now = [1000.0]
    fetch_count = [0]
    catalog = [
        _model_entry("text/only:free", modality="text->text", input_modalities=["text"]),
        _model_entry(
            "paid/vision:free",
            prompt_price="0.001",
            completion_price="0",
        ),
        _model_entry(
            "acme/ultra-document-ocr-vl:free",
            context_length=1_000_000,
            supported_parameters=["structured_outputs", "response_format"],
        ),
        _model_entry(
            "google/gemma-4-26b-a4b-it:free",
            context_length=262_144,
            supported_parameters=["response_format"],
        ),
    ]

    async def _fake_get(self, url, headers=None):
        fetch_count[0] += 1
        return httpx.Response(
            200,
            json={"data": catalog},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    router = FreeVisionModelRouter(
        models_url="https://openrouter.ai/api/v1/models",
        ttl_sec=21600,
        max_candidates=5,
        clock=lambda: now[0],
    )

    cands1 = await router.get_candidates()
    assert cands1[0] == "acme/ultra-document-ocr-vl:free"
    assert "google/gemma-4-26b-a4b-it:free" in cands1
    assert "text/only:free" not in cands1
    assert "paid/vision:free" not in cands1
    assert fetch_count[0] == 1

    # Within 6h TTL -> cache hit, no extra network call
    now[0] += 3600.0
    cands2 = await router.get_candidates()
    assert cands2 == cands1
    assert fetch_count[0] == 1

    # After 6h TTL expires -> re-discovers newly added free model
    catalog.append(
        _model_entry(
            "nvidia/nemotron-3.5-super-vl:free",
            context_length=1_000_000,
            supported_parameters=["structured_outputs", "response_format"],
        )
    )
    now[0] += 21600.0
    cands3 = await router.get_candidates()
    assert fetch_count[0] == 2
    assert "nvidia/nemotron-3.5-super-vl:free" in cands3


@pytest.mark.asyncio
async def test_seed_fallback_when_openrouter_models_endpoint_fails(monkeypatch):
    async def _fail_get(self, url, headers=None):
        raise httpx.ConnectError("offline", request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", _fail_get)
    router = FreeVisionModelRouter(
        models_url="https://openrouter.ai/api/v1/models",
        max_candidates=5,
    )
    cands = await router.get_candidates()
    assert cands == parse_seed_models()
    assert cands[0] == "nvidia/nemotron-3.5-super-vl:free"
    assert router.get_status_snapshot()["source"] == "seed_fallback"


@pytest.mark.asyncio
async def test_exponential_cooldown_60_180_600_and_reset_on_success(monkeypatch):
    now = [500.0]
    models = [
        _model_entry("vendor/m1-vl:free", supported_parameters=["structured_outputs"]),
        _model_entry("vendor/m2-vl:free"),
    ]

    async def _fake_get(self, url, headers=None):
        return httpx.Response(200, json={"data": models}, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    router = FreeVisionModelRouter(ttl_sec=21600, clock=lambda: now[0])
    assert await router.get_candidates() == ["vendor/m1-vl:free", "vendor/m2-vl:free"]

    # 1st failure -> 60s
    assert router.record_failure("vendor/m1-vl:free", status_code=429, reason="rate_limit") == COOLDOWN_STEPS_SEC[0]
    assert router.is_in_cooldown("vendor/m1-vl:free") is True
    assert await router.get_candidates() == ["vendor/m2-vl:free"]

    # After 61s, m1 returns; 2nd failure -> 180s
    now[0] += 61.0
    assert router.is_in_cooldown("vendor/m1-vl:free") is False
    assert router.record_failure("vendor/m1-vl:free", status_code=503, reason="overloaded") == 180.0

    # After 181s, 3rd failure -> 600s
    now[0] += 181.0
    assert router.record_failure("vendor/m1-vl:free", status_code=500, reason="error") == 600.0

    # After 601s, success clears streak back to 60s on a future failure
    now[0] += 601.0
    router.record_success("vendor/m1-vl:free", latency_ms=800.0)
    assert router.is_in_cooldown("vendor/m1-vl:free") is False
    assert router.record_failure("vendor/m1-vl:free", status_code=429) == 60.0

    # Timeout failure jumps straight to min_cooldown_sec=180s
    router.record_success("vendor/m1-vl:free", latency_ms=500.0)
    assert (
        router.record_failure(
            "vendor/m1-vl:free", reason="timeout", min_cooldown_sec=180.0
        )
        == 180.0
    )


@pytest.mark.asyncio
async def test_first_free_model_success_skips_deepseek_and_logs_tier_free(monkeypatch, caplog):
    reset_default_router()
    monkeypatch.setattr(settings, "OCR_AUTO_FREE_ENABLED", True)
    called_models: list[str] = []
    seen_payloads: list[dict[str, Any]] = []

    async def _fake_get(self, url, headers=None):
        return httpx.Response(
            200,
            json={
                "data": [
                    _model_entry(
                        "nvidia/nemotron-3.5-super-vl:free",
                        context_length=1_000_000,
                        supported_parameters=["structured_outputs", "response_format"],
                    ),
                    _model_entry("google/gemma-4-26b-a4b-it:free"),
                ]
            },
            request=httpx.Request("GET", url),
        )

    async def _fake_post(self, url, headers=None, json=None):
        called_models.append(json["model"])
        seen_payloads.append(json)
        return _ok_chat('{"student_name": "Aliyev Vali", "name_confidence": 0.96}')

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    router = FreeVisionModelRouter(models_url="https://openrouter.ai/api/v1/models")
    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://openrouter.ai/api/v1",
        api_key="sk-test",
        model="deepseek/deepseek-v4.1-flash-1214",
        router=router,
    )
    with caplog.at_level(logging.INFO, logger="app.services.ocr_service"):
        res = await provider.extract_name_and_open_answers(b"img", None, [])

    assert res["student_name"] == "Aliyev Vali"
    assert called_models == ["nvidia/nemotron-3.5-super-vl:free"]
    assert "deepseek/deepseek-v4.1-flash-1214" not in called_models
    assert seen_payloads[0]["reasoning"] == {"effort": "none"}
    assert any(
        "OCR ok model=nvidia/nemotron-3.5-super-vl:free tier=free latency=" in rec.message
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_429_empty_json_and_reasoning_reject_failover_to_next_free_model(monkeypatch):
    called_models: list[tuple[str, bool]] = []

    async def _fake_get(self, url, headers=None):
        return httpx.Response(
            200,
            json={
                "data": [
                    _model_entry(
                        "nvidia/nemotron-3.5-super-vl:free",
                        context_length=1_000_000,
                        supported_parameters=["structured_outputs"],
                    ),
                    _model_entry(
                        "particle-ai/particle-1:free",
                        context_length=1_000_000,
                        supported_parameters=["structured_outputs"],
                    ),
                    _model_entry("google/gemma-4-26b-a4b-it:free"),
                ]
            },
            request=httpx.Request("GET", url),
        )

    async def _fake_post(self, url, headers=None, json=None):
        mid = json["model"]
        has_reasoning = "reasoning" in json
        called_models.append((mid, has_reasoning))

        if mid == "nvidia/nemotron-3.5-super-vl:free":
            return _fake_http_response(429, {"error": "rate_limit"})
        if mid == "particle-ai/particle-1:free":
            # Returns empty JSON {} -> fails strict validation -> moves on
            return _ok_chat("{}")
        if mid == "google/gemma-4-26b-a4b-it:free":
            # Rejects reasoning param once with 400, succeeds on retry without it!
            if has_reasoning:
                return _fake_http_response(
                    400,
                    {"error": {"message": "reasoning parameter is not supported"}},
                    text="reasoning parameter is not supported",
                )
            return _ok_chat('{"student_name": "Karimova Dilnoza", "name_confidence": 0.93}')
        raise AssertionError(f"Unexpected model call: {mid}")

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    router = FreeVisionModelRouter(models_url="https://openrouter.ai/api/v1/models")
    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://openrouter.ai/api/v1",
        api_key="sk-test",
        model="deepseek/deepseek-v4.1-flash-1214",
        router=router,
    )
    res = await provider.extract_name_and_open_answers(b"img", None, [])
    assert res["student_name"] == "Karimova Dilnoza"
    assert called_models == [
        ("nvidia/nemotron-3.5-super-vl:free", True),
        ("particle-ai/particle-1:free", True),
        ("google/gemma-4-26b-a4b-it:free", True),
        ("google/gemma-4-26b-a4b-it:free", False),
    ]
    assert router.is_in_cooldown("nvidia/nemotron-3.5-super-vl:free") is True
    assert router.is_in_cooldown("particle-ai/particle-1:free") is True
    assert router.is_in_cooldown("google/gemma-4-26b-a4b-it:free") is False


@pytest.mark.asyncio
async def test_all_free_models_fail_or_return_invalid_triggers_deepseek_fallback(
    monkeypatch, caplog
):
    called_models: list[str] = []

    async def _fake_get(self, url, headers=None):
        return httpx.Response(
            200,
            json={
                "data": [
                    _model_entry(
                        "nvidia/nemotron-3.5-super-vl:free",
                        supported_parameters=["structured_outputs"],
                    ),
                    _model_entry("google/gemma-4-26b-a4b-it:free"),
                ]
            },
            request=httpx.Request("GET", url),
        )

    async def _fake_post(self, url, headers=None, json=None):
        mid = json["model"]
        called_models.append(mid)
        if mid == "nvidia/nemotron-3.5-super-vl:free":
            return _ok_chat('{"student_name": "", "name_confidence": 0.0}')  # blank name
        if mid == "google/gemma-4-26b-a4b-it:free":
            return _ok_chat("not valid json {{{")  # unparseable
        if mid == "deepseek/deepseek-v4.1-flash-1214":
            assert json.get("reasoning") == {"effort": "none"}
            return _ok_chat('{"student_name": "DeepSeek Backup", "name_confidence": 0.99}')
        raise AssertionError(f"Unexpected model: {mid}")

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    router = FreeVisionModelRouter(models_url="https://openrouter.ai/api/v1/models")
    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://openrouter.ai/api/v1",
        api_key="sk-test",
        model="deepseek/deepseek-v4.1-flash-1214",
        router=router,
    )
    with caplog.at_level(logging.INFO, logger="app.services.ocr_service"):
        res = await provider.extract_name_and_open_answers(b"img", None, [])

    assert res["student_name"] == "DeepSeek Backup"
    assert called_models == [
        "nvidia/nemotron-3.5-super-vl:free",
        "google/gemma-4-26b-a4b-it:free",
        "deepseek/deepseek-v4.1-flash-1214",
    ]
    assert any(
        "OCR ok model=deepseek/deepseek-v4.1-flash-1214 tier=paid_fallback latency=" in rec.message
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_paid_fallback_sends_reasoning_none_and_retries_without_on_400(monkeypatch):
    """Regression: paid DeepSeek fallback sends reasoning=none and retries once without on 400."""
    paid_attempts: list[bool] = []

    async def _fake_get(self, url, headers=None):
        return httpx.Response(
            200,
            json={"data": [_model_entry("nvidia/nemotron-3.5-super-vl:free")]},
            request=httpx.Request("GET", url),
        )

    async def _fake_post(self, url, headers=None, json=None):
        mid = json["model"]
        if mid == "nvidia/nemotron-3.5-super-vl:free":
            return _fake_http_response(429, {"error": "rate_limit"})
        if mid == "deepseek/deepseek-v4.1-flash-1214":
            has_reasoning = "reasoning" in json
            paid_attempts.append(has_reasoning)
            if has_reasoning:
                assert json["reasoning"] == {"effort": "none"}
                return _fake_http_response(
                    400,
                    {"error": {"message": "reasoning not supported"}},
                    text="reasoning not supported",
                )
            return _ok_chat('{"1": "A", "2": "B", "3": "C"}')
        raise AssertionError(f"Unexpected model: {mid}")

    monkeypatch.setattr(httpx.AsyncClient, "get", _fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", _fake_post)

    router = FreeVisionModelRouter(models_url="https://openrouter.ai/api/v1/models")
    provider = OpenAICompatibleVisionOCR(
        api_base_url="https://openrouter.ai/api/v1",
        api_key="sk-test",
        model="deepseek/deepseek-v4.1-flash-1214",
        router=router,
    )
    res = await provider._vision_json_multi(["img1", "img2"], "read mcq", {})
    assert res == {"1": "A", "2": "B", "3": "C"}
    assert paid_attempts == [True, False]


def test_strict_ocr_validators():
    assert _is_valid_header_result({"student_name": "Toshmatov Ali"}) is True
    assert _is_valid_header_result({"student_name": ""}) is False
    assert _is_valid_header_result({"student_name": "Noma'lum"}) is False
    assert _is_valid_header_result({"student_name": "null"}) is False

    closed_20 = _make_closed_validator([str(i) for i in range(1, 21)])
    assert closed_20({"1": "A"}) is False  # too sparse for 20 questions
    # Accuracy-first gate: silently dropped rows (9/20) must FAIL so the router
    # escalates to the paid model instead of grading missing rows as blank.
    assert closed_20({str(i): "B" for i in range(1, 10)}) is False
    assert closed_20({str(i): "B" for i in range(1, 18)}) is True  # >= 85% coverage
    assert closed_20({str(i): "B" for i in range(1, 21)}) is True
    assert closed_20({str(i): "Z" for i in range(1, 21)}) is False  # invalid MCQ letters

    open_v = _make_open_validator(["36a", "36b"])
    assert open_v({"open_answers": {"36a": {"value": "", "confidence": 0.0}}}) is False
    assert open_v({"open_answers": {"36a": {"value": "1/2", "confidence": 0.9}}}) is True
