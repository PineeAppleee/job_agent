"""Tools the agent can use. Every tool is wrapped with:
   - @logged : writes every call (input, output, latency, tokens, errors) to SQLite
   - @retry  : exponential backoff on failures (each attempt is logged separately)
The approval gate lives in send_message(): it refuses to run unless a human approved the draft.
"""
import contextvars
import functools
import html
import json
import os
import re
import time

import requests
from pydantic import BaseModel, Field

import db

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv is optional
    pass

run_id_var = contextvars.ContextVar("run_id", default="manual")
_usage = {"in": 0, "out": 0}


class ApprovalRequired(Exception):
    """Raised when something tries to send a draft a human has not approved."""


# ------------------------------------------------------------------ decorators
def retry(attempts=3):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            base = float(os.getenv("RETRY_BASE_DELAY", "1"))
            for i in range(attempts):
                try:
                    return fn(*a, **kw)
                except ApprovalRequired:
                    raise  # never retry a blocked action
                except Exception:
                    if i == attempts - 1:
                        raise
                    time.sleep(base * (2 ** i))
        return wrapper
    return deco


def _safe(obj, limit=2000):
    try:
        return json.dumps(obj, default=str)[:limit]
    except Exception:
        return str(obj)[:limit]


def logged(tool_name):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            _usage["in"] = _usage["out"] = 0
            start, status, error, out = time.time(), "ok", None, None
            try:
                out = fn(*a, **kw)
                return out
            except Exception as e:
                status, error = "error", f"{type(e).__name__}: {e}"
                raise
            finally:
                db.log_tool_call(
                    run_id_var.get(), tool_name, _safe({"args": a, "kwargs": kw}), _safe(out),
                    status, int((time.time() - start) * 1000),
                    _usage["in"], _usage["out"], error,
                )
        return wrapper
    return deco


# ------------------------------------------------------------------ LLM helpers
PROVIDERS = {
    # name: (endpoint, env var holding the key, default model)
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", None),
}


def api_key_present():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    return bool(os.getenv(PROVIDERS[provider][1]))


def call_llm(system, user, max_tokens=600):
    """Call any OpenAI-compatible provider (Groq or OpenRouter). Waits and retries on 429."""
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    if provider not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER must be one of {list(PROVIDERS)}")
    url, key_env, default_model = PROVIDERS[provider]
    key = os.getenv(key_env)
    if not key:
        raise RuntimeError(f"{key_env} is not set (put it in your .env file)")
    model = os.getenv("MODEL") or default_model
    if not model:
        raise RuntimeError("Set MODEL in .env (for OpenRouter pick a model ending in :free)")

    time.sleep(float(os.getenv("LLM_DELAY", "0")))  # optional pacing for free-tier limits
    for attempt in range(4):
        r = requests.post(
            url, timeout=60, headers={"Authorization": f"Bearer {key}"},
            json={"model": model, "max_tokens": max_tokens, "temperature": 0.3,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]},
        )
        if r.status_code == 429 and attempt < 3:  # free-tier rate limit: wait, then try again
            try:
                wait = float(r.headers.get("retry-after", 20))
            except ValueError:
                wait = 20
            if float(os.getenv("RETRY_BASE_DELAY", "1")) > 0:
                time.sleep(min(wait, 60))
            continue
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage") or {}
        _usage["in"] += usage.get("prompt_tokens", 0)
        _usage["out"] += usage.get("completion_tokens", 0)
        return data["choices"][0]["message"]["content"] or ""
    raise RuntimeError("rate limited too many times")


def ask_json(model_cls, system, user):
    """Ask the LLM for JSON, validate with Pydantic, re-ask once if it is malformed."""
    prompt, last_err = user, None
    for _ in range(2):
        text = call_llm(system, prompt)
        try:
            return model_cls.model_validate_json(text[text.index("{"): text.rindex("}") + 1])
        except ValueError as e:  # includes pydantic ValidationError
            last_err = e
            prompt = user + f"\n\nYour previous reply was invalid ({e}). Reply with ONLY valid JSON."
    raise ValueError(f"LLM returned invalid JSON twice: {last_err}")


def clean_html(text):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def job_text(job):
    return (f"Title: {job['title']}\nCompany: {job['company']}\nLocation: {job['location']}\n"
            f"Description: {job['description'][:2000]}")


# ------------------------------------------------------------------ tools
class ScoreResult(BaseModel):
    score: int = Field(ge=0, le=100)
    reason: str


SCORE_SYSTEM = (
    "You screen job openings for an entry-level candidate. Compare the job with the candidate "
    "profile and reply with ONLY JSON: {\"score\": <0-100 fit>, \"reason\": \"<one sentence>\"}. "
    "Score low if the job needs far more experience than the candidate has."
)

DRAFT_SYSTEM = (
    "You write short, honest job-application messages for an entry-level candidate. "
    "Max 120 words. Use ONLY facts in the candidate profile; never invent skills, employers or "
    "numbers. Mention one or two relevant skills/projects that match the job. Friendly, "
    "professional tone, no cliches. Output only the message text."
)


@retry()
@logged("search_jobs")
def search_jobs(query, limit=10):
    """Fetch openings from Remotive's public API (no key needed) and store them."""
    r = requests.get("https://remotive.com/api/remote-jobs",
                     params={"search": query, "limit": limit}, timeout=15)
    r.raise_for_status()
    jobs = []
    for j in r.json().get("jobs", [])[:limit]:
        job = {
            "id": f"remotive-{j['id']}",
            "title": j.get("title", ""),
            "company": j.get("company_name", ""),
            "location": j.get("candidate_required_location", ""),
            "url": j.get("url", ""),
            "description": clean_html(j.get("description", "")),
        }
        db.upsert_job(job)
        jobs.append(job)
    return [{"id": j["id"], "title": j["title"], "company": j["company"]} for j in jobs]


@retry()
@logged("score_match")
def score_match(job, profile):
    r = ask_json(ScoreResult, SCORE_SYSTEM, f"CANDIDATE PROFILE:\n{profile}\n\nJOB:\n{job_text(job)}")
    db.update_job(job["id"], score=r.score, reason=r.reason, status="SCORED")
    return r.model_dump()


@retry()
@logged("draft_message")
def draft_message(job, profile):
    """Draft an outreach message and store it as AWAITING_APPROVAL. Does NOT send anything."""
    msg = call_llm(DRAFT_SYSTEM, f"CANDIDATE PROFILE:\n{profile}\n\nJOB:\n{job_text(job)}").strip()
    draft_id = db.create_draft(job["id"], msg)
    db.update_job(job["id"], status="DRAFTED")
    return {"draft_id": draft_id, "chars": len(msg)}


@retry()
@logged("send_message")
def send_message(draft_id):
    """THE APPROVAL GATE. Refuses unless a human approved the draft; idempotent."""
    d = db.get_draft(draft_id)
    if d is None:
        raise ValueError(f"draft {draft_id} not found")
    if d["status"] == "SENT":
        return {"draft_id": draft_id, "already_sent": True}
    if d["status"] != "APPROVED":
        raise ApprovalRequired(f"draft {draft_id} is {d['status']}, not APPROVED")
    if not db.mark_sent(draft_id):  # atomic APPROVED -> SENT, so a retry can't double-send
        return {"draft_id": draft_id, "already_sent": True}
    # "Sending" = saving to ./outbox. To send for real, replace this with the Gmail API
    # (create a draft first!) or SMTP.
    os.makedirs("outbox", exist_ok=True)
    with open(os.path.join("outbox", f"draft_{draft_id}.txt"), "w", encoding="utf-8") as f:
        f.write(d["message"])
    return {"draft_id": draft_id, "sent": True}
