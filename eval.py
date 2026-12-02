"""Mini evaluation: how often does the agent's shortlist agree with YOUR judgement?

1) python eval.py            -> writes labels.csv (fill the 'my_label' column with 1 = good fit, 0 = not)
2) python eval.py            -> run again once labelled to get agreement numbers for your resume
"""
import csv
import os
import sys

import db

THRESHOLD = int(os.getenv("THRESHOLD", "60"))
db.init()
jobs = [j for j in db.list_jobs() if j["score"] is not None]

if not os.path.exists("labels.csv"):
    with open("labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["job_id", "title", "company", "agent_score", "my_label"])
        for j in jobs:
            w.writerow([j["id"], j["title"], j["company"], j["score"], ""])
    print(f"Wrote labels.csv with {len(jobs)} jobs. Fill 'my_label' (1/0), then re-run.")
    sys.exit()

rows = [r for r in csv.DictReader(open("labels.csv", encoding="utf-8")) if r["my_label"] in ("0", "1")]
if not rows:
    sys.exit("No labelled rows yet. Fill the my_label column with 1 or 0.")

tp = fp = tn = fn = 0
for r in rows:
    agent_yes, me_yes = int(r["agent_score"]) >= THRESHOLD, r["my_label"] == "1"
    tp += agent_yes and me_yes
    fp += agent_yes and not me_yes
    tn += (not agent_yes) and (not me_yes)
    fn += (not agent_yes) and me_yes

n = len(rows)
print(f"Labelled jobs: {n}")
print(f"Agreement (accuracy): {(tp + tn) / n:.0%}")
print(f"Precision (shortlisted jobs I also liked): {tp / (tp + fp):.0%}" if tp + fp else "Precision: n/a")
print(f"Recall (good jobs the agent found): {tp / (tp + fn):.0%}" if tp + fn else "Recall: n/a")

drafts = [d for s in ("APPROVED", "SENT", "REJECTED") for d in db.drafts_by_status(s)]
if drafts:
    ok = sum(d["status"] in ("APPROVED", "SENT") for d in drafts)
    print(f"Draft approval rate: {ok}/{len(drafts)} = {ok / len(drafts):.0%}")
