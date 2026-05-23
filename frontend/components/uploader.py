import time

import requests
import streamlit as st


def render(api_url: str) -> None:
    st.subheader("Upload a Document")
    st.caption("Supported formats: PDF, TXT, Markdown")

    new_col = st.text_input("Collection name", placeholder="my-research")
    uploaded = st.file_uploader("Choose file", type=["pdf", "txt", "md"])

    if st.button("🚀 Upload & Index", disabled=not (uploaded and new_col), type="primary"):
        try:
            resp = requests.post(
                f"{api_url}/documents/upload",
                files={"file": (uploaded.name, uploaded.getvalue())},
                data={"collection": new_col},
                timeout=30,
            )
            if not resp.ok:
                st.error(resp.json().get("detail", "Upload failed"))
                return

            task_id = resp.json()["task_id"]
            st.info(f"Task started: `{task_id[:8]}...`")
            progress_bar = st.progress(0, text="Waiting for worker...")

            for _ in range(180):
                time.sleep(1)
                try:
                    status_resp = requests.get(f"{api_url}/tasks/{task_id}", timeout=5)
                    if not status_resp.ok:
                        continue
                    status = status_resp.json()
                    state = status.get("state", "PENDING")
                    info = status.get("info") or {}

                    if state == "PROGRESS":
                        pct = info.get("pct", 0)
                        step = info.get("step", "processing")
                        progress_bar.progress(pct / 100, text=f"⏳ {step}")
                    elif state == "SUCCESS":
                        progress_bar.progress(1.0, text="✅ Done!")
                        result = info or {}
                        st.success(
                            f"Indexed **{result.get('chunks', '?')} chunks** "
                            f"into collection `{new_col}`. Refresh to use it."
                        )
                        break
                    elif state == "FAILURE":
                        progress_bar.empty()
                        st.error(f"Indexing failed: {info}")
                        break
                except Exception:
                    pass
        except requests.exceptions.ConnectionError:
            st.error("⚠️ Cannot connect to backend.")
