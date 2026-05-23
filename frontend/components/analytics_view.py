from datetime import datetime

import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


def render(api_url: str) -> None:
    st.subheader("Query Analytics")

    try:
        stats_resp = requests.get(f"{api_url}/analytics/stats", timeout=5)
        logs_resp = requests.get(f"{api_url}/analytics/logs?limit=50", timeout=5)
    except requests.exceptions.ConnectionError:
        st.warning("⚠️ Cannot connect to backend.")
        return

    if stats_resp.ok:
        stats = stats_resp.json()
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Queries", stats.get("total_queries", 0))
        col2.metric("Avg Latency", f"{stats.get('avg_latency_ms', 0):.0f} ms")
        col3.metric("Collections Used", len(stats.get("collections", {})))

        collections = stats.get("collections", {})
        if collections:
            fig = px.bar(
                x=list(collections.keys()),
                y=list(collections.values()),
                labels={"x": "Collection", "y": "Queries"},
                title="Queries per Collection",
                color_discrete_sequence=["#4F8BF9"],
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    if logs_resp.ok:
        logs = logs_resp.json().get("logs", [])
        if logs:
            import pandas as pd

            df = pd.DataFrame(logs)
            df["time"] = df["ts"].apply(
                lambda x: datetime.fromtimestamp(x).strftime("%H:%M:%S")
            )

            fig2 = go.Figure()
            fig2.add_trace(
                go.Scatter(
                    x=df["time"],
                    y=df["latency_ms"],
                    mode="lines+markers",
                    name="Latency (ms)",
                    line=dict(color="#F94F4F"),
                )
            )
            fig2.update_layout(
                title="Response Latency — last 50 queries",
                xaxis_title="Time",
                yaxis_title="ms",
            )
            st.plotly_chart(fig2, use_container_width=True)

            st.subheader("Recent Queries")
            st.dataframe(
                df[["time", "collection", "question", "latency_ms"]].head(10),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No queries logged yet. Ask a question in the Chat tab.")
