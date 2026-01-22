import json

import requests
import streamlit as st

BACKEND_URL = "http://localhost:8000/support"

st.set_page_config(page_title="Multi-Step Support Agent", page_icon="💬", layout="centered")

st.title("Multi-Step Support Agent (LangGraph)")

st.markdown(
    """
This demo sends your support ticket to a LangGraph-based backend that:

1. Classifies the ticket as **Billing**, **Technical**, or **Other**.
2. For **Billing**: calls a stub Billing API.
3. For **Technical**: runs a stub RAG retriever, then calls the LLM.
4. Returns a **final user-facing response** and a **structured JSON summary**.
"""
)

st.subheader("Ticket Details")

col1, col2 = st.columns(2)
with col1:
    ticket_id = st.text_input("Ticket ID (optional)")
with col2:
    account_id = st.text_input("Account ID (optional, used for Billing)")

ticket_text = st.text_area(
    "Describe your issue",
    height=200,
    placeholder="Example: I was double-chargedor my subscription this month...",
)

if st.button("Submit Ticket", type="primary"):
    if not ticket_text.strip():
        st.warning("Please enter a ticket description first.")
    else:
        payload = {
            "ticket_id": ticket_id or None,
            "ticket_text": ticket_text,
            "user_metadata": {"account_id": account_id} if account_id else {},
        }

        with st.spinner("Contacting support agent..."):
            try:
                resp = requests.post(BACKEND_URL, json=payload, timeout=60)
            except Exception as e:  # pragma: no cover - UI convenience
                st.error(f"Failed to contact backend: {e}")
            else:
                if not resp.ok:
                    st.error(f"Backend error {resp.status_code}: {resp.text}")
                else:
                    data = resp.json()

                    st.markdown("---")
                    st.subheader("Agent Response")
                    st.write(data.get("final_answer", "(no answer)").strip())

                    st.subheader("Structured Summary (JSON)")
                    st.json(data.get("summary_json", {}))

st.markdown("\n\n")
st.caption("Backend: FastAPI + LangGraph · Frontend: Streamlit · This is a demo setup with stubbed Billing & RAG.")
