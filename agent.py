"""Orchestrates one run: search -> score -> shortlist -> draft -> (stop: human approval)."""
import uuid

import db
import tools


def run_pipeline(query, profile, max_jobs=10, threshold=60, progress=lambda m: None):
    run_id = uuid.uuid4().hex[:8]
    token = tools.run_id_var.set(run_id)
    stats = {"found": 0, "shortlisted": 0, "skipped": 0, "failed": 0, "drafted": 0}
    try:
        jobs = tools.search_jobs(query, limit=max_jobs)   # hard cap = max_jobs per run
        stats["found"] = len(jobs)
        for j in jobs:
            job = db.get_job(j["id"])
            if job["status"] not in ("FOUND", "FAILED"):   # already processed in an earlier run
                continue
            try:
                progress(f"Scoring: {job['title']} @ {job['company']}")
                s = tools.score_match(job, profile)
                if s["score"] < threshold:
                    db.update_job(job["id"], status="SKIPPED")
                    stats["skipped"] += 1
                    continue
                stats["shortlisted"] += 1
                progress(f"Drafting ({s['score']}/100): {job['title']}")
                tools.draft_message(job, profile)
                stats["drafted"] += 1
            except Exception as e:   # one bad job must not kill the run
                db.update_job(job["id"], status="FAILED", reason=f"{type(e).__name__}: {e}"[:300])
                stats["failed"] += 1
    finally:
        tools.run_id_var.reset(token)
    return run_id, stats
