"""Exercise real client boundaries without sending data to either provider."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from app.agents.interactive import analyze_request
from app.ui.streamlit_app import demo_backup_allowed
from config.settings import get_settings
from llm.backup import GeminiClient
from llm.groq_client import GroqClient, GroqUnavailable
from rag.models import Chunk, Page, PolicyDocument, PolicyLensError

MODEL = "gemini-3.1-flash-lite"
FACTS = {"items": [{"statement": "Wait 24 months.",
                    "citations": [{"id": "E1", "quote": "Wait 24 months."}]}]}
CHUNK = Chunk("long-id", "p", "Wait 24 months.", 1, "Terms", "demo.pdf")


class Index:
    def retrieve(self, policy_id, query, k):
        return [CHUNK]


def response(text, finish="STOP"):
    return httpx.Response(200, request=httpx.Request("POST", "https://example.org"),
                          json={"candidates": [{"finishReason": finish, "content": {"parts": [
                              {"thought": True, "text": "ignored"}, {"text": text}]}}]})


def primary(status):
    client = GroqClient(api_key="test", max_retries=0)
    error = Exception("private error")
    error.status_code = status
    create = Mock(side_effect=error)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, create


def ask(client, backup, cache, generate=True):
    return analyze_request(Index(), "Ask Question", generate=generate, cache=cache, client=client,
                           backup=backup, policy_id="p", query="Waiting period?")


@pytest.mark.parametrize("status", [429, 408, 500, 502, 503, 504])
def test_backup_restores_ids_and_caches_without_exposing_key(monkeypatch, status):
    post = Mock(return_value=response(json.dumps(FACTS)))
    monkeypatch.setattr(httpx, "post", post)
    client, create = primary(status)
    backup = GeminiClient("private-key", MODEL)
    cache = {}
    result = ask(client, backup, cache)
    assert result["provider"] == "Gemini" and result["facts"][0]["citations"][0]["id"] == "long-id"
    assert ask(client, backup, cache)["cached"]
    assert create.call_count == post.call_count == 1
    assert post.call_args.kwargs["headers"]["x-goog-api-key"] == "private-key"
    assert "private-key" not in post.call_args.args[0] + json.dumps(cache)
    assert "Wait 24 months." in post.call_args.kwargs["json"]["contents"][0]["parts"][0]["text"]
    assert ask(client, None, cache)["mode"] == "passages"
    assert post.call_count == 1


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413])
def test_no_forwarding_for_nontransient_errors(status):
    client, create = primary(status)
    backup = Mock(model=MODEL)
    assert ask(client, backup, {})["mode"] == "passages"
    backup.complete_json.assert_not_called()
    assert create.call_count == 1


@pytest.mark.parametrize("outcome", [
    response("bad JSON"), response("{}"), response("{}", "SAFETY"),
    response("{}", "MAX_TOKENS"), httpx.TimeoutException("private error"),
    httpx.Response(429, request=httpx.Request("POST", "https://example.org")),
])
def test_both_fail_show_passages_and_allow_retry(monkeypatch, outcome):
    post = Mock(side_effect=[outcome])
    monkeypatch.setattr(httpx, "post", post)
    client, _ = primary(429)
    cache = {}
    result = ask(client, GeminiClient("private-key", MODEL), cache)
    assert result["mode"] == "passages" and result["sources"] and not cache
    assert "private" not in json.dumps(result)
    assert post.call_count == 1


def test_groq_success_and_no_consent():
    primary_client = Mock()
    primary_client.complete_json.return_value = FACTS
    backup = Mock(model=MODEL)
    assert ask(primary_client, backup, {}, False)["mode"] == "passages"
    primary_client.complete_json.assert_not_called()
    assert ask(primary_client, backup, {})["provider"] == "Groq"
    primary_client.complete_json.side_effect = PolicyLensError("malformed output")
    assert ask(primary_client, backup, {})["mode"] == "passages"
    backup.complete_json.assert_not_called()


def test_backup_cannot_skip_grounding(monkeypatch):
    bad = {"items": [{**FACTS["items"][0], "statement": "Wait 24 days."}]}
    monkeypatch.setattr(httpx, "post", Mock(return_value=response(json.dumps(bad))))
    result = ask(primary(429)[0], GeminiClient("key", MODEL), {})
    assert result["evidence_status"] == "insufficient" and not result["facts"]


def test_demo_restrictions():
    state = dict(generation_enabled=True, backup_enabled=True, policy_demo=True)
    assert demo_backup_allowed(state, "Executive Summary")
    assert not demo_backup_allowed(state, "Compare Policies")
    assert demo_backup_allowed(dict(state, policy_b_demo=True), "Compare Policies")
    assert not demo_backup_allowed(state, "Claim Check")
    assert demo_backup_allowed(state, "Claim Check", demo_bill=True)
    assert not demo_backup_allowed(state, "Ask Question")
    assert demo_backup_allowed(state, "Ask Question", confirmed_question=True)
    for key in state:
        assert not demo_backup_allowed({**state, key: False}, "Risk Analysis")
    assert not demo_backup_allowed(state, "unknown")


def test_checkbox_consent_resets_on_question_edit(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    get_settings.cache_clear()
    try:
        app = AppTest.from_file(str(Path(__file__).parents[1] / "app/ui/streamlit_app.py"), default_timeout=15)
        app.session_state["policy"] = PolicyDocument("p", "demo.pdf", [Page(1, CHUNK.text)], [CHUNK])
        app.session_state["policy_demo"] = True
        app.session_state["pipeline"] = Index()
        app.run()
        app.checkbox(key="consent").check().run()
        app.checkbox(key="gemini_consent").check().run()
        app.text_area[0].set_value("Waiting period?").run()
        app.checkbox(key="demo_question").check().run()
        mock = Mock(side_effect=GroqUnavailable("rate limit"))
        monkeypatch.setattr(GroqClient, "complete_json", mock)
        post = Mock(return_value=response(json.dumps(FACTS)))
        monkeypatch.setattr(httpx, "post", post)
        next(b for b in app.button if b.label == "Get an answer").click().run()
        assert not app.exception and app.session_state["results"]["question"]["provider"] == "Gemini"
        app.text_area[0].set_value("A different question").run()
        assert not app.checkbox(key="demo_question").value
        next(b for b in app.button if b.label == "Get an answer").click().run()
        assert not app.exception and post.call_count == 1
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("route", ["Executive Summary", "Risk Analysis", "Claim Check", "Compare Policies"])
def test_backup_routes(monkeypatch, route):
    class DemoIndex(Index):
        def get_policy(self, policy_id):
            return PolicyDocument(policy_id, "demo.pdf", chunks=[CHUNK])

        def retrieve(self, policy_id, query, k):
            return [Chunk(policy_id, policy_id, CHUNK.text, 1, "Terms", "demo.pdf")]

    kwargs = {}
    answer = FACTS
    if route == "Claim Check":
        kwargs["bill_source"] = (Path(__file__).parents[1] / "data/synthetic_bills/health_cataract.pdf").read_bytes()
        answer = {"selections": [{"topic": "waiting_period", "citations": [{"id": "E1", "quote": CHUNK.text}]}]}
    if route == "Compare Policies":
        kwargs["policy_id_b"] = "b"
        answer = {"items": [{"statement": "Both documents mention waiting periods.",
                             "citations": [{"id": cid, "quote": CHUNK.text} for cid in ("E1", "E2")]}]}
    post = Mock(return_value=response(json.dumps(answer)))
    monkeypatch.setattr(httpx, "post", post)
    client, create = primary(429)
    result = analyze_request(DemoIndex(), route, generate=True, cache={}, policy_id="p",
                             client=client, backup=GeminiClient("key", MODEL), **kwargs)
    assert result["provider"] == "Gemini" and result["sources"]
    assert create.call_count == post.call_count == 1
    if route == "Claim Check":
        assert result["claim_status"] == "not_assessed"
        assert "Fictional Vision Clinic" not in str(post.call_args)


@pytest.mark.parametrize("status,expected", [(429, "rate limit"), (403, "access was denied"), (503, "HTTP 503")])
def test_sanitized_gemini_diagnostics(monkeypatch, status, expected):
    reply = httpx.Response(status, request=httpx.Request("POST", "https://example.org"),
                           text="private payload")
    monkeypatch.setattr(httpx, "post", Mock(return_value=reply))
    with pytest.raises(PolicyLensError, match=expected) as error:
        GeminiClient("private-key", MODEL).complete_json("system", "question", {})
    assert "private" not in str(error.value)
