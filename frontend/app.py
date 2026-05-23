import uuid

import requests
import streamlit as st

from frontend.components.analytics_view import render as analytics_render
from frontend.components.chat import render as chat_render
from frontend.components.uploader import render as uploader_render

API_URL = "http://localhost:8000/api"

st.set_page_config(page_title="DocuMind Pro", page_icon="🧠", layout="wide")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("🧠 DocuMind Pro")
    st.caption("Production RAG Platform")
    st.divider()

    try:
        resp = requests.get(f"{API_URL}/collections", timeout=3)
        collections = resp.json().get("collections", []) if resp.ok else []
    except Exception:
        collections = []
        st.warning("⚠️ Backend not reachable")

    selected = st.selectbox(
        "Active collection",
        options=collections if collections else ["(none)"],
    )

    st.divider()
    st.caption(f"Session: `{st.session_state.session_id[:8]}...`")

    if st.button("🔄 New Session"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    if collections and selected != "(none)" and st.button("🗑️ Delete collection", type="secondary"):
        resp = requests.delete(f"{API_URL}/collections/{selected}")
        if resp.ok:
            st.success(f"Deleted '{selected}'")
            st.rerun()

tab_chat, tab_upload, tab_analytics = st.tabs(["💬 Chat", "📤 Upload", "📊 Analytics"])

with tab_chat:
    chat_render(API_URL, selected, st.session_state.session_id)

with tab_upload:
    uploader_render(API_URL)

with tab_analytics:
    analytics_render(API_URL)
