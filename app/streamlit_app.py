"""Local demo chat for Glow Guide.

    streamlit run app/streamlit_app.py        (expects the API on http://localhost:8000)
"""
from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.environ.get("GLOW_API_URL", "http://localhost:8000")
STATUS_LABEL = {"answered": "Answered from sources", "refused_medical": "Medical question: no advice given",
                "out_of_scope": "Outside what I know", "dont_know": "Not enough evidence", "error": "Error"}
EXAMPLES = ["Fragrance-free moisturizer under $30 for dry skin",
            "Do reviewers say the Supergoop! Unseen Sunscreen leaves a white cast?",
            "What do people say about the rhode Peptide Lip Tint?",
            "What do recent reviews say about the Summer Fridays CC Me serum?",
            "How much salicylic acid is allowed in EU leave-on skincare?",
            "Is retinol safe while pregnant?"]

st.set_page_config(page_title="Glow Guide", page_icon="✨", layout="wide")
st.title("Glow Guide")
st.caption("A skincare advisor that answers only from Sephora products, real reviews (2008 to 2025) and EU CosIng "
           "ingredient facts, and shows its sources.")

with st.sidebar:
    st.subheader("Try one")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["pending"] = ex
    show_trace = st.toggle("Show trace", value=False)
    show_checks = st.toggle("Show answer checks", value=True)
    try:
        h = httpx.get(f"{API}/health", timeout=5).json()
        st.caption(f"API {h['status']} · model {h['llm']} · {h['products']:,} products · {h['reviews']:,} review snippets")
    except Exception:
        st.warning(f"API not reachable at {API}. Start it with `make api`.")

if "history" not in st.session_state:
    st.session_state["history"] = []

question = st.chat_input("Ask about skincare products, reviews or ingredients")
question = question or st.session_state.pop("pending", None)

for turn in st.session_state["history"]:
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant"):
        st.write(turn["a"]["answer"])

if question:
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching products, reviews and ingredient facts..."):
            try:
                res = httpx.post(f"{API}/chat", json={"question": question, "include_trace": True}, timeout=300).json()
            except Exception as e:
                st.error(f"Request failed: {e}")
                st.stop()
        st.write(res["answer"])
        meta = f"{STATUS_LABEL.get(res['status'], res['status'])} · intent: {res['intent']} · {res['latency_ms'] / 1000:.1f}s"
        if res.get("filters"):
            meta += f" · filters: {res['filters']}"
        st.caption(meta)
        if res["citations"]:
            with st.expander(f"Sources ({len(res['citations'])})", expanded=True):
                for c in res["citations"]:
                    st.markdown(f"**[{c['id']}] {c['title']}**")
                    st.caption(c["text"][:500] + ("..." if len(c["text"]) > 500 else ""))
        if show_checks and res.get("checks"):
            ch = res["checks"]
            with st.expander(f"Answer checks: {ch['supported']}/{ch['claims']} claims supported"):
                st.json(ch)
        if show_trace and res.get("trace"):
            with st.expander("Trace"):
                for s in res["trace"]["spans"]:
                    st.markdown(f"`{s['name']}` {s['duration_ms']:.0f} ms")
                    st.json(s["attributes"], expanded=False)
        st.session_state["history"].append({"q": question, "a": res})
