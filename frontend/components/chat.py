import requests
import streamlit as st


def render(api_url: str, selected_collection: str, session_id: str) -> None:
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
        if selected_collection == "(none)":
            st.warning("Upload and select a collection first.")
            return

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    resp = requests.post(
                        f"{api_url}/query",
                        json={
                            "collection": selected_collection,
                            "question": prompt,
                            "session_id": session_id,
                        },
                        timeout=90,
                    )
                    if resp.ok:
                        data = resp.json()
                        st.markdown(data["answer"])
                        if data.get("sources"):
                            with st.expander("📚 Sources"):
                                for s in data["sources"]:
                                    st.markdown(f"**{s['source']}** — page {s['page']}")
                                    st.caption(s["excerpt"])
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": data["answer"],
                                "sources": data.get("sources", []),
                            }
                        )
                    else:
                        st.error(resp.json().get("detail", "Query failed"))
                except requests.exceptions.ConnectionError:
                    st.error("⚠️ Cannot connect to backend. Is the API server running?")
