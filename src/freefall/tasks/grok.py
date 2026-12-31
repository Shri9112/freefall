"""Direct xAI structured planning for scoped document workflows."""

import asyncio
import json

import httpx

from ..config import DEFAULT_GROK_MODEL, GROK_BASE_URL
from ..providers._http import _safe_error_text
from .workflow import WorkflowError

URL = f"{GROK_BASE_URL}/responses"
MODEL = DEFAULT_GROK_MODEL
NAME = "Grok plan + Local"
DEADLINE = 24


def require_key(key):
    if not key:
        raise WorkflowError("Grok key unavailable. Save XAI_API_KEY in Settings > Models > API keys.")


async def plan(key, instruction, payload, schema, *, transport=None):
    require_key(key)
    request = {
        "model": MODEL,
        "store": False,
        "reasoning": {"effort": "low"},
        "max_output_tokens": 768,
        "input": [{"role": "system", "content": instruction}, {"role": "user", "content": payload}],
        "text": {"format": {"type": "json_schema", "name": "freefall_plan", "schema": schema, "strict": True}},
    }
    try:
        async with (
            asyncio.timeout(DEADLINE),
            httpx.AsyncClient(
                timeout=httpx.Timeout(DEADLINE, connect=6),
                trust_env=False,
                follow_redirects=False,
                transport=transport,
            ) as client,
        ):
            response = await client.post(URL, headers={"Authorization": f"Bearer {key}"}, json=request)
    except (httpx.TimeoutException, TimeoutError) as exc:
        raise WorkflowError("Grok did not respond within the time limit.") from exc
    except httpx.TransportError as exc:
        raise WorkflowError("Freefall could not connect to Grok.") from exc
    if not response.is_success:
        reason = _safe_error_text(response.content, limit=200)
        raise WorkflowError(f"Grok returned HTTP {response.status_code}." + (f" {reason}" if reason else ""))
    try:
        body = response.json()
        if body["status"] != "completed":
            raise ValueError("unfinished response")
        parts = [
            part["text"]
            for item in body["output"]
            if item["type"] == "message"
            for part in item["content"]
            if part["type"] == "output_text"
        ]
        result = json.loads("".join(parts))
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError("Grok returned an incomplete or invalid plan.") from exc
    usage = body.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    return result, {
        name: usage[name] for name in ("input_tokens", "output_tokens", "total_tokens") if type(usage.get(name)) is int
    }
