"""SQLite storage: jobs, drafts (approval state) and the tool-call audit log."""
import os
import sqlite3
import time


def _path():
    return os.getenv("DB_PATH", "agent.db")


def conn():
    c = sqlite3.connect(_path())
    c.row_factory = sqlite3.Row
    return c


def init():
    with conn() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                title TEXT, company TEXT, location TEXT, url TEXT, description TEXT,
                status TEXT DEFAULT 'FOUND',   -- FOUND, SCORED, SKIPPED, DRAFTED, FAILED
                score INTEGER, reason TEXT,
                created_at REAL
            );
            CREATE TABLE IF NOT EXISTS drafts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT,
                message TEXT,
                status TEXT DEFAULT 'AWAITING_APPROVAL',  -- APPROVED, REJECTED, SENT
                created_at REAL, decided_at REAL, sent_at REAL
            );
            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT, ts REAL, tool TEXT,
                input TEXT, output TEXT,
                status TEXT, latency_ms INTEGER,
                tokens_in INTEGER, tokens_out INTEGER, error TEXT
            );
            """
        )


# ---------- jobs ----------
def upsert_job(job):
    """Insert a job; if it already exists keep its status/score (so we never redo work)."""
    with conn() as c:
        c.execute(
            "INSERT OR IGNORE INTO jobs (id,title,company,location,url,description,created_at) "
            "VALUES (?,?,?,?,?,?,?)",
            (job["id"], job["title"], job["company"], job["location"],
             job["url"], job["description"], time.time()),
        )


JOB_COLUMNS = {"status", "score", "reason"}


def update_job(job_id, **fields):
    assert set(fields) <= JOB_COLUMNS, "unknown job column"
    sets = ", ".join(f"{k}=?" for k in fields)
    with conn() as c:
        c.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), job_id))


def get_job(job_id):
    with conn() as c:
        row = c.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    return dict(row) if row else None


def list_jobs():
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM jobs ORDER BY created_at DESC")]


# ---------- drafts ----------
def create_draft(job_id, message):
    with conn() as c:
        cur = c.execute(
            "INSERT INTO drafts (job_id,message,created_at) VALUES (?,?,?)",
            (job_id, message, time.time()),
        )
        return cur.lastrowid


def get_draft(draft_id):
    with conn() as c:
        row = c.execute("SELECT * FROM drafts WHERE id=?", (draft_id,)).fetchone()
    return dict(row) if row else None


def drafts_by_status(status):
    with conn() as c:
        rows = c.execute(
            "SELECT d.*, j.title, j.company, j.url, j.score, j.reason "
            "FROM drafts d JOIN jobs j ON j.id = d.job_id "
            "WHERE d.status=? ORDER BY d.created_at DESC",
            (status,),
        ).fetchall()
    return [dict(r) for r in rows]


def decide_draft(draft_id, status, message=None):
    """Human decision: APPROVED or REJECTED (optionally with the edited message)."""
    assert status in ("APPROVED", "REJECTED")
    with conn() as c:
        if message is None:
            c.execute("UPDATE drafts SET status=?, decided_at=? WHERE id=? AND status='AWAITING_APPROVAL'",
                      (status, time.time(), draft_id))
        else:
            c.execute("UPDATE drafts SET status=?, message=?, decided_at=? WHERE id=? AND status='AWAITING_APPROVAL'",
                      (status, message, time.time(), draft_id))


def mark_sent(draft_id):
    """Atomic: only an APPROVED draft can become SENT, and only once. Returns True if it changed."""
    with conn() as c:
        cur = c.execute(
            "UPDATE drafts SET status='SENT', sent_at=? WHERE id=? AND status='APPROVED'",
            (time.time(), draft_id),
        )
        return cur.rowcount == 1


# ---------- audit log ----------
def log_tool_call(run_id, tool, inp, out, status, latency_ms, tin, tout, error):
    with conn() as c:
        c.execute(
            "INSERT INTO tool_calls (run_id,ts,tool,input,output,status,latency_ms,tokens_in,tokens_out,error) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (run_id, time.time(), tool, inp, out, status, latency_ms, tin, tout, error),
        )


def tool_calls(limit=200):
    with conn() as c:
        return [dict(r) for r in c.execute(
            "SELECT * FROM tool_calls ORDER BY id DESC LIMIT ?", (limit,))]
