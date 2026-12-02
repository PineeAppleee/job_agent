"""Streamlit UI. Run with:  streamlit run app.py"""
import os

import pandas as pd
import streamlit as st

import agent
import db
import tools

db.init()
st.set_page_config(page_title="Job Agent", layout="wide")
st.title("Job-search agent with human approval")

# ---------------- sidebar: run the agent ----------------
with st.sidebar:
    st.header("Run the agent")
    query = st.text_input("Job search keywords", "python developer")
    max_jobs = st.slider("Max jobs per run", 1, 30, 8)
    threshold = st.slider("Shortlist if score >=", 0, 100, 60)
    default_profile = open("profile.txt", encoding="utf-8").read() if os.path.exists("profile.txt") else ""
    profile = st.text_area("Your profile", default_profile, height=260)
    if st.button("Find jobs & draft messages", type="primary"):
        if not tools.api_key_present():
            st.error("Set your API key (GROQ_API_KEY or OPENROUTER_API_KEY) in the .env file first.")
        else:
            with st.spinner("Agent running..."):
                run_id, stats = agent.run_pipeline(query, profile, max_jobs, threshold)
            st.success(f"Run {run_id}: {stats}")

tab_approve, tab_send, tab_log = st.tabs(["1. Approve drafts", "2. Approved / Sent", "Tool-call log"])

# ---------------- tab 1: human approval ----------------
with tab_approve:
    pending = db.drafts_by_status("AWAITING_APPROVAL")
    st.caption(f"{len(pending)} draft(s) waiting for you. Nothing is sent until you approve AND click Send.")
    for d in pending:
        with st.expander(f"{d['title']} @ {d['company']}  |  fit {d['score']}/100", expanded=True):
            st.write(f"**Why it matched:** {d['reason']}")
            st.write(d["url"])
            msg = st.text_area("Message (edit if you like)", d["message"], key=f"msg{d['id']}", height=170)
            c1, c2, _ = st.columns([1, 1, 6])
            if c1.button("Approve", key=f"ok{d['id']}"):
                db.decide_draft(d["id"], "APPROVED", message=msg)
                st.rerun()
            if c2.button("Reject", key=f"no{d['id']}"):
                db.decide_draft(d["id"], "REJECTED")
                st.rerun()

# ---------------- tab 2: send approved ----------------
with tab_send:
    approved = db.drafts_by_status("APPROVED")
    st.subheader(f"Approved ({len(approved)})")
    for d in approved:
        st.write(f"**{d['title']}** @ {d['company']}")
        st.text(d["message"])
        if st.button("Send", key=f"send{d['id']}"):
            try:
                st.write(tools.send_message(d["id"]))
                st.rerun()
            except Exception as e:
                st.error(f"Send failed: {e}")
    st.subheader("Sent")
    for d in db.drafts_by_status("SENT"):
        st.write(f"Sent: {d['title']} @ {d['company']}  (saved in ./outbox/draft_{d['id']}.txt)")

# ---------------- tab 3: audit log ----------------
with tab_log:
    rows = db.tool_calls()
    if rows:
        df = pd.DataFrame(rows)
        runs = ["all"] + sorted(df["run_id"].unique().tolist())
        pick = st.selectbox("Run", runs)
        if pick != "all":
            df = df[df["run_id"] == pick]
        df["time"] = pd.to_datetime(df["ts"], unit="s")
        st.dataframe(df[["time", "run_id", "tool", "status", "latency_ms",
                         "tokens_in", "tokens_out", "error", "input", "output"]],
                     use_container_width=True)
        ok = (df["status"] == "ok").mean() * 100
        st.caption(f"{len(df)} calls | {ok:.0f}% succeeded | "
                   f"avg latency {df['latency_ms'].mean():.0f} ms | "
                   f"tokens in/out {int(df['tokens_in'].sum())}/{int(df['tokens_out'].sum())}")
    else:
        st.info("No tool calls yet. Run the agent from the sidebar.")
