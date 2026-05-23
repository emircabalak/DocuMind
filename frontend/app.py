import streamlit as st
import requests

API_URL = "http://localhost:8000/api"

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄", layout="wide")
st.title("📄 RAG Document Assistant")

# --- Sidebar: document management ---
with st.sidebar:
    st.header("Collections")

    try:
        resp = requests.get(f"{API_URL}/collections", timeout=5)
        collections = resp.json().get("collections", [])
    except Exception:
        collections = []
        st.warning("⚠️ Backend not reachable. Make sure the API is running.")

    selected = st.selectbox(
        "Active collection",
        options=collections if collections else ["(none)"],
    )

    st.divider()
    st.subheader("Upload a document")

    new_col = st.text_input("Collection name", placeholder="research-papers")
    uploaded = st.file_uploader("Choose file (PDF, TXT, MD)", type=["pdf", "txt", "md"])

    if st.button("Upload & Index", disabled=not (uploaded and new_col)):
        with st.spinner("Indexing..."):
            resp = requests.post(
                f"{API_URL}/documents/upload",
                files={"file": (uploaded.name, uploaded.getvalue())},
                data={"collection": new_col},
            )
        if resp.ok:
            st.success(resp.json()["message"])
            st.rerun()
        else:
            st.error(resp.json().get("detail", "Upload failed"))

    st.divider()
    if collections and st.button("🗑️ Delete selected collection", type="secondary"):
        resp = requests.delete(f"{API_URL}/collections/{selected}")
        if resp.ok:
            st.success(f"Deleted '{selected}'")
            st.rerun()
        else:
            st.error(resp.json().get("detail", "Delete failed"))

# --- Main: chat interface ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['source']}** — page {s['page']}")
                    st.caption(s["excerpt"])

if prompt := st.chat_input("Ask a question about your documents..."):
    if selected == "(none)":
        st.warning("Upload and select a collection first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                resp = requests.post(
                    f"{API_URL}/query",
                    json={"collection": selected, "question": prompt},
                )
            if resp.ok:
                data = resp.json()
                st.markdown(data["answer"])
                if data["sources"]:
                    with st.expander("📚 Sources"):
                        for s in data["sources"]:
                            st.markdown(f"**{s['source']}** — page {s['page']}")
                            st.caption(s["excerpt"])
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "sources": data["sources"],
                })
            else:
                st.error(resp.json().get("detail", "Query failed"))
