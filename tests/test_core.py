import json

import pytest

import agent
import db
import tools

JOB = {"id": "j1", "title": "Python Dev", "company": "Acme", "location": "Remote",
       "url": "http://x", "description": "Python and SQL"}


def make_draft(job=JOB):
    db.upsert_job(job)
    return db.create_draft(job["id"], "Hello there")


# ---------- approval gate ----------
def test_unapproved_draft_cannot_be_sent():
    did = make_draft()
    with pytest.raises(tools.ApprovalRequired):
        tools.send_message(did)
    assert db.get_draft(did)["status"] == "AWAITING_APPROVAL"


def test_rejected_draft_cannot_be_sent():
    did = make_draft()
    db.decide_draft(did, "REJECTED")
    with pytest.raises(tools.ApprovalRequired):
        tools.send_message(did)


def test_approved_draft_sends_once_only():
    did = make_draft()
    db.decide_draft(did, "APPROVED")
    assert tools.send_message(did)["sent"] is True
    assert tools.send_message(did)["already_sent"] is True   # idempotent
    assert db.get_draft(did)["status"] == "SENT"


# ---------- logging ----------
def test_every_call_is_logged_including_errors():
    did = make_draft()
    with pytest.raises(tools.ApprovalRequired):
        tools.send_message(did)
    rows = db.tool_calls()
    assert rows[0]["tool"] == "send_message"
    assert rows[0]["status"] == "error"
    assert "ApprovalRequired" in rows[0]["error"]


# ---------- retries + JSON validation ----------
def test_retry_recovers_after_transient_failures(monkeypatch):
    calls = {"n": 0}

    def flaky(system, user, max_tokens=700):
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("api timeout")
        return '{"score": 80, "reason": "good fit"}'

    monkeypatch.setattr(tools, "call_llm", flaky)
    db.upsert_job(JOB)
    result = tools.score_match(JOB, "profile")
    assert result["score"] == 80
    scored = [r for r in db.tool_calls() if r["tool"] == "score_match"]
    assert [r["status"] for r in scored][::-1] == ["error", "error", "ok"]  # all attempts logged


def test_malformed_json_is_reasked_once(monkeypatch):
    replies = iter(["sorry, here you go: not json", '{"score": 55, "reason": "ok"}'])
    monkeypatch.setattr(tools, "call_llm", lambda *a, **k: next(replies))
    db.upsert_job(JOB)
    assert tools.score_match(JOB, "p")["score"] == 55


# ---------- pipeline resilience ----------
def test_pipeline_continues_when_one_job_fails(monkeypatch):
    jobs = [dict(JOB, id="a"), dict(JOB, id="b")]
    for j in jobs:
        db.upsert_job(j)
    monkeypatch.setattr(tools, "search_jobs", lambda q, limit=10: [{"id": j["id"]} for j in jobs])

    def fake_score(job, profile):
        if job["id"] == "a":
            raise RuntimeError("boom")
        db.update_job(job["id"], score=90, reason="great", status="SCORED")
        return {"score": 90, "reason": "great"}

    monkeypatch.setattr(tools, "score_match", fake_score)
    monkeypatch.setattr(tools, "call_llm", lambda *a, **k: "Hi, I'd love to apply.")
    run_id, stats = agent.run_pipeline("python", "profile", max_jobs=2)
    assert stats["failed"] == 1 and stats["drafted"] == 1
    assert db.get_job("a")["status"] == "FAILED"
    assert db.get_job("b")["status"] == "DRAFTED"
    assert len(db.drafts_by_status("AWAITING_APPROVAL")) == 1   # waits for a human


def test_low_score_jobs_are_skipped(monkeypatch):
    db.upsert_job(JOB)
    monkeypatch.setattr(tools, "search_jobs", lambda q, limit=10: [{"id": "j1"}])
    monkeypatch.setattr(tools, "call_llm", lambda *a, **k: '{"score": 20, "reason": "needs 8 yrs"}')
    _, stats = agent.run_pipeline("python", "profile")
    assert stats["skipped"] == 1 and stats["drafted"] == 0


# ---------- provider call (Groq/OpenRouter style) ----------
class FakeResp:
    def __init__(self, status, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._body


def test_call_llm_handles_429_then_succeeds(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    ok = {"choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2}}
    responses = iter([FakeResp(429, headers={"retry-after": "1"}), FakeResp(200, ok)])
    monkeypatch.setattr(tools.requests, "post", lambda *a, **k: next(responses))
    assert tools.call_llm("sys", "user") == "hello"


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        tools.call_llm("s", "u")
