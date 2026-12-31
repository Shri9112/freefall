import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from freefall.tasks import daily, grok, multistep


async def report(_):
    pass


@pytest.fixture
def xai(monkeypatch):
    requests = []
    client = httpx.AsyncClient

    def respond(request):
        assert str(request.url) == grok.URL
        assert request.headers["authorization"] == "Bearer fixture"
        packet = json.loads(request.content)
        assert packet["store"] is False and "tools" not in packet
        assert packet["text"]["format"]["strict"] is True
        payload = json.loads(packet["input"][1]["content"])
        requests.append(payload)
        result = (
            {"criteria": ["offline"]} if "request" in payload else {"source_order": [1, 2], "priorities": ["deadlines"]}
        )
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {"type": "reasoning"},
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": json.dumps(result)},
                        ],
                    },
                ],
                "usage": {"input_tokens": 30, "output_tokens": 10},
            },
        )

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: client(**(kwargs | {"transport": httpx.MockTransport(respond)}))
    )
    return requests


def test_grok_comparison_uses_only_criteria_and_writes_verified_output(tmp_path, xai):
    a = tmp_path / "Private A.md"
    b = tmp_path / "Private B.md"
    a.write_text("Offline use: Works without Wi-Fi.")
    b.write_text("Offline use: Requires Wi-Fi.")
    job = replace(daily.parse(f'Grok plan: Compare "{a}" and "{b}" for offline use.'), parent=tmp_path)
    receipt = asyncio.run(daily.run(job, model="unused", base="", grok_key="fixture", report=report))
    assert receipt["route"] == "grok" and receipt["grok_attempted"] == 1 and receipt["gemini_attempted"] == 0
    assert receipt["grok_usage"]["input_tokens"] == 30
    brief = (tmp_path / job.goal / "DECISION_BRIEF.md").read_text()
    assert "Works without Wi-Fi." in brief and "Grok plan + Local" in brief
    assert xai == [{"request": "offline use", "available_criteria": daily.CRITERIA}]


def test_grok_handoff_keeps_source_text_local(tmp_path, xai, monkeypatch):
    a = tmp_path / "Private A.md"
    b = tmp_path / "Private B.md"
    a.write_text("First check is due on Thursday.")
    b.write_text("Second check is due on Friday.")
    job = multistep.parse(f'Prepare "Handoff" from "{a}" and "{b}" in "{tmp_path}" for "Find deadlines".', "grok")

    async def extract(goal, offered, model, base):
        assert "deadlines" in goal
        return [(1, offered[0]["text"])]

    monkeypatch.setattr(multistep.workflow, "extract", extract)
    result = asyncio.run(
        multistep.run(
            job,
            model="qwen",
            base="",
            data_dir=tmp_path,
            grok_key="fixture",
            gemini_key="",
            gemini_model=daily.MODEL,
            report=report,
        )
    )
    assert "Grok plan + Local" in result
    assert xai == [{"objective": "Find deadlines", "source_count": 2}]
    assert (tmp_path / "Handoff" / "PROMPT.md").is_file()


def test_grok_without_key_falls_back_locally(tmp_path, xai, monkeypatch):
    a = tmp_path / "A.md"
    b = tmp_path / "B.md"
    a.write_text("Offline use: Works without Wi-Fi.")
    b.write_text("Offline use: Requires Wi-Fi.")
    job = replace(daily.parse(f'Compare "{a}" and "{b}" for offline use.', preference="grok"), parent=tmp_path)

    async def local(*args):
        return {"criteria": ["offline"]}

    monkeypatch.setattr(daily, "ollama_json", local)
    receipt = asyncio.run(daily.run(job, model="qwen", base="", gemini_key="unused", report=report))
    assert receipt["route"] == "local" and receipt["requested_route"] == "grok"
    assert receipt["grok_attempted"] == 0 and receipt["gemini_attempted"] == 0
    assert "XAI_API_KEY" in receipt["fallback"] and not xai
    assert daily.parse("Copy PDFs from Downloads to a review folder.", preference="grok").route == "local"


def test_grok_times_out_without_retry(monkeypatch):
    attempts = []

    async def stall(request):
        attempts.append(request.url)
        await asyncio.sleep(1)

    monkeypatch.setattr(grok, "DEADLINE", 0.01)
    with pytest.raises(ValueError, match="time limit"):
        asyncio.run(grok.plan("fixture", "Instructions", "{}", {}, transport=httpx.MockTransport(stall)))
    assert len(attempts) == 1
