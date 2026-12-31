"""Unit tests for free-tier cloud presets, Gemma/OpenRouter compatibility, and model coordinate spaces."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import contextmanager
from unittest.mock import patch

import httpx

from freefall.commands import NORM1000, PIXELS, model_space
from freefall.config import Config
from freefall.providers import _http, get_provider
from freefall.providers.base import Frame, Message, ProviderError
from freefall.providers.gemini import build_payload as gemini_payload
from freefall.providers.gemini import default_thinking

FRAME = Frame(b"\xff\xd8jpeg", 320, 200, 0.0)


@contextmanager
def _mock_http(handler):
    orig = dict(_http._clients)
    _http._clients.clear()
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with patch.object(_http, "client", return_value=client):
        try:
            yield client
        finally:
            asyncio.run(client.aclose())
            _http._clients.clear()
            _http._clients.update(orig)


def _sse(*events) -> httpx.Response:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})


def test_groq_and_nvidia_presets_and_spaces():
    with patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test", "NVIDIA_API_KEY": "nvapi-test"}, clear=False):
        cfg = Config()
        groq = get_provider("groq:qwen/qwen3.8-27b", cfg)
        assert groq.vendor == "groq"
        assert groq.base_url == "https://api.groq.com/openai/v1"
        assert groq._key == "gsk_test"
        assert groq.coordinate_space == NORM1000

        nvidia = get_provider("nvidia:nvidia/llama-3.1-nemotron-70b-instruct", cfg)
        assert nvidia.vendor == "nvidia"
        assert nvidia.base_url == "https://integrate.api.nvidia.com/v1"
        assert nvidia._key == "nvapi-test"
        assert nvidia.coordinate_space == PIXELS


def test_model_space_mappings():
    assert model_space("qwen3.5:2b-q4_K_M") == NORM1000
    assert model_space("mertkayacs/deixis-0.8b:q4_k_m") == NORM1000
    assert model_space("google/gemini-2.5-flash-lite") == NORM1000
    assert model_space("qwen2.5vl:7b") == PIXELS


def test_gemma_folds_system_prompt_and_skips_thinking():
    assert default_thinking("gemma-3-27b-it") is None

    msgs = [Message("system", "act safely"), Message("user", "click Export")]
    gemma_body = gemini_payload(msgs, [FRAME], 200, None, allow_system_instruction=False)
    assert "systemInstruction" not in gemma_body
    assert gemma_body["contents"][0]["role"] == "user"
    texts = [p["text"] for p in gemma_body["contents"][0]["parts"] if "text" in p]
    assert "act safely" in texts[0] and "click Export" in texts[1]

    gem_body = gemini_payload(msgs, [FRAME], 200, {"thinkingBudget": 0}, allow_system_instruction=True)
    assert gem_body["systemInstruction"]["parts"][0]["text"] == "act safely"
    assert gem_body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}


def test_openrouter_retries_with_mandatory_reasoning_and_preserves_401():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_bodies.append(body)
        if body.get("reasoning") == {"enabled": False}:
            return httpx.Response(400, json={"error": {"message": "Reasoning is mandatory for this model"}})
        return _sse({"choices": [{"delta": {"content": "wait 1\n"}}]})

    async def _run():
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test"}, clear=False):
            provider = get_provider("openrouter:openrouter/free", Config())
            chunks = [c async for c in provider.stream([Message("user", "hi")], images=[FRAME], max_tokens=50)]
            return provider, "".join(chunks)

    with _mock_http(handler):
        provider, out = asyncio.run(_run())

    assert out == "wait 1\n"
    assert len(seen_bodies) == 2
    assert seen_bodies[0]["reasoning"] == {"enabled": False}
    assert seen_bodies[1]["reasoning"] == {"effort": "low", "exclude": True}
    assert provider.reasoning_required is True

    def auth_fail(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid key"}})

    async def _run_401():
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test"}, clear=False):
            provider = get_provider("openrouter:openrouter/free", Config())
            async for _ in provider.stream([Message("user", "hi")], images=[FRAME], max_tokens=50):
                pass

    with _mock_http(auth_fail):
        try:
            asyncio.run(_run_401())
        except ProviderError as exc:
            assert "401" in str(exc)
        else:
            raise AssertionError("expected ProviderError on HTTP 401")
