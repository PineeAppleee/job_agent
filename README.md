# Job-search agent with human approval

An LLM-powered agent that finds job openings, scores them against your profile, drafts a tailored
message for each good match, and then **stops and waits for a human to approve** before anything is sent.

## Architecture

```
Remotive API -> search_jobs -> score_match (LLM) -> shortlist -> draft_message (LLM)
                                                                      |
                                                           AWAITING_APPROVAL
                                                                      |
                                     human: Approve / Edit / Reject (Streamlit UI)
                                                                      |
                                      send_message  (refuses unless status == APPROVED)
```
Every tool call is written to SQLite (`tool_calls` table): input, output, latency, tokens, errors.

## Key design decisions
- **Approval gate is enforced in code**, not in the prompt: `send_message` raises `ApprovalRequired`
  unless the draft was approved. The LLM cannot bypass it.
- **Idempotent send**: an atomic `APPROVED -> SENT` update means a retry can never double-send.
- **Failure handling**: exponential-backoff retries (each attempt logged), Pydantic-validated LLM JSON
  with one re-ask, and one failing job never stops the run (it is marked FAILED).
- **Cost control**: hard cap on jobs per run; already-processed jobs are never re-scored.
- The code controls the workflow order; the LLM does scoring and writing.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env        # then put your free GROQ_API_KEY (or OpenRouter key) in .env
# edit profile.txt with your real details
streamlit run app.py
python -m pytest            # run the tests
```

## Evaluate it (gives you real numbers for your resume)
```bash
python eval.py   # writes labels.csv -> fill my_label with 1/0 -> run again
```

## Ideas to extend
- Add Greenhouse/Lever or Adzuna as extra job sources
- Replace the `./outbox` file write in `send_message` with Gmail API drafts
- Let the LLM choose tools itself with native tool calling (the gate still protects `send_message`)
- Deploy on Streamlit Community Cloud and add a demo video
