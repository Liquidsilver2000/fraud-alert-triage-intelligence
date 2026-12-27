"""Interactive imbalanced-fraud alert triage under fixed analyst capacity."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.model import evaluate_time_based_queue, generate_alert_data

st.set_page_config(page_title="Fraud Alert Triage Intelligence", page_icon="F", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] { background: #07111f; color: #eef5ff; }
    [data-testid="stSidebar"] { background: #0d1b2a; }
    .lab-banner { border: 1px solid #20cddd; border-radius: 16px; padding: 1.1rem 1.4rem;
        background: linear-gradient(115deg, #102235, #0b1524); margin-bottom: 1.2rem; }
    .lab-kicker { color: #20cddd; letter-spacing: .16em; font-size: .72rem; font-weight: 700; }
    div[data-testid="stMetric"] { background: #102235; border: 1px solid #1a5663;
        border-radius: 12px; padding: .8rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="lab-banner">
      <div class="lab-kicker">THE PREDICTIVE INTELLIGENCE LAB / PROJECT 05</div>
      <h1>Fraud Alert Triage &amp; Investigation Intelligence</h1>
      <p>Prioritize a synthetic alert backlog against a fixed analyst-review capacity.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.warning(
    "Synthetic alert-ranking demonstration. This model is not a fraud finding, payment block, "
    "customer accusation, or replacement for an investigator."
)

with st.sidebar:
    st.header("Scenario controls")
    alert_count = st.slider("Synthetic alerts", 900, 5_000, 1_800, step=100)
    seed = st.number_input("Random seed", min_value=0, max_value=99_999, value=42)
    capacity = st.slider("Alerts analysts can review", 0.02, 0.30, 0.08, step=0.01)

data = generate_alert_data(n_alerts=alert_count, random_state=int(seed))
queue, metrics = evaluate_time_based_queue(data, review_capacity=float(capacity))
selected = queue[queue["selected_for_review"]]

kpis = st.columns(4)
kpis[0].metric("Holdout average precision", f"{metrics['test_average_precision']:.3f}")
kpis[1].metric("Holdout fraud prevalence", f"{metrics['test_fraud_rate']:.1%}")
kpis[2].metric("Precision at capacity", f"{metrics['precision_at_capacity']:.1%}")
kpis[3].metric("Recall at capacity", f"{metrics['recall_at_capacity']:.1%}")

queue_tab, explore_tab, workflow_tab = st.tabs(
    ["Investigation queue", "Data exploration", "Technical workflow"]
)
with queue_tab:
    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            queue,
            x="event_time",
            y="risk_score",
            color=queue["synthetic_fraud"].map({0: "Synthetic non-fraud", 1: "Synthetic fraud"}),
            symbol="selected_for_review",
            title="Time-based holdout scores and review selection",
            color_discrete_map={"Synthetic non-fraud": "#20cddd", "Synthetic fraud": "#ff8b72"},
            hover_data=["alert_id", "transaction_amount", "queue_rank"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.histogram(
            queue,
            x="risk_score",
            color="selected_for_review",
            nbins=24,
            title="Holdout score distribution by queue inclusion",
            color_discrete_sequence=["#8c9bad", "#20cddd"],
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    st.subheader(f"Ranked review queue ({len(selected):,} of {len(queue):,} holdout alerts)")
    st.dataframe(
        selected.sort_values("queue_rank").head(100),
        width="stretch",
        hide_index=True,
    )

with explore_tab:
    st.subheader("Synthetic alert population")
    st.write(
        f"Generated {len(data):,} alerts; synthetic positive-label rate: "
        f"{data['synthetic_fraud'].mean():.1%}."
    )
    st.dataframe(data.head(50), width="stretch", hide_index=True)

with workflow_tab:
    st.subheader("Time-aware investigation workflow")
    st.markdown(
        """
        1. Generate timestamped fictional events with an imbalanced synthetic label.
        2. Sort chronologically and train a class-weighted logistic regression on the first 70%.
        3. Score only the later 30% holdout; no holdout labels or future rows enter training.
        4. Rank holdout alerts and select the top alerts allowed by the capacity control.
        5. Compare average precision with holdout prevalence and inspect
           precision/recall at capacity.
        """
    )
    st.info(
        "Baseline average precision equals holdout prevalence "
        f"({metrics['baseline_average_precision']:.3f}). "
        "Risk scores are not calibrated probabilities; queue rank is a review aid only."
    )

left, right = st.columns(2)
left.download_button(
    "Download synthetic alert data",
    data=data.to_csv(index=False).encode("utf-8"),
    file_name="synthetic_fraud_alerts.csv",
    mime="text/csv",
)
right.download_button(
    "Download time-holdout queue",
    data=queue.to_csv(index=False).encode("utf-8"),
    file_name="time_holdout_investigation_queue.csv",
    mime="text/csv",
)
st.caption("All transactions, events, investigator capacity, and labels are synthetic.")
