"""Time-aware synthetic alert ranking for a capacity-constrained review queue."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "transaction_amount",
    "local_hour",
    "velocity_1h",
    "device_mismatch_score",
    "merchant_risk_score",
    "prior_alert_count",
]
TARGET = "synthetic_fraud"


def generate_alert_data(n_alerts: int = 1_800, random_state: int = 42) -> pd.DataFrame:
    """Generate timestamped fictional alerts with a deliberately imbalanced label."""
    if n_alerts < 500:
        raise ValueError("n_alerts must be at least 500 for a useful time-based holdout.")

    rng = np.random.default_rng(random_state)
    amount = np.clip(rng.lognormal(4.2, 1.0, n_alerts), 2, 25_000)
    hour = rng.integers(0, 24, n_alerts)
    velocity = rng.poisson(2.2, n_alerts)
    device_mismatch = rng.beta(1.5, 4.0, n_alerts)
    merchant_risk = rng.beta(2.0, 4.0, n_alerts)
    prior_alerts = rng.poisson(0.8, n_alerts)
    night_activity = ((hour < 5) | (hour >= 23)).astype(float)

    log_odds = (
        -5.5
        + amount / 1_800
        + velocity * 0.16
        + device_mismatch * 1.7
        + merchant_risk * 1.4
        + prior_alerts * 0.20
        + night_activity * 0.35
    )
    fraud_probability = 1 / (1 + np.exp(-np.clip(log_odds, -12, 5)))
    return pd.DataFrame(
        {
            "alert_id": [f"ALT-{index:06d}" for index in range(1, n_alerts + 1)],
            "event_time": pd.date_range(
                "2025-01-01", periods=n_alerts, freq="15min", tz="UTC"
            ),
            "transaction_amount": amount.round(2),
            "local_hour": hour,
            "velocity_1h": velocity,
            "device_mismatch_score": device_mismatch.round(4),
            "merchant_risk_score": merchant_risk.round(4),
            "prior_alert_count": prior_alerts,
            TARGET: rng.binomial(1, fraud_probability),
        }
    )


def evaluate_time_based_queue(
    data: pd.DataFrame, review_capacity: float = 0.08
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Train on earlier events and score only later holdout alerts."""
    if not 0.0 < review_capacity <= 1.0:
        raise ValueError("review_capacity must be in the interval (0, 1].")
    ordered = data.sort_values("event_time").reset_index(drop=True)
    split_index = int(len(ordered) * 0.70)
    train = ordered.iloc[:split_index]
    test = ordered.iloc[split_index:].copy()
    if train[TARGET].nunique() != 2 or test[TARGET].nunique() != 2:
        raise ValueError("Both time partitions must contain positive and negative alerts.")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=500, random_state=42),
    )
    model.fit(train[FEATURES], train[TARGET])
    test["risk_score"] = model.predict_proba(test[FEATURES])[:, 1]
    review_count = max(1, int(np.ceil(len(test) * review_capacity)))
    ranked = test.sort_values("risk_score", ascending=False).copy()
    ranked["queue_rank"] = np.arange(1, len(ranked) + 1)
    ranked["selected_for_review"] = ranked["queue_rank"] <= review_count

    selected_labels = ranked.loc[ranked["selected_for_review"], TARGET]
    true_positives = int(selected_labels.sum())
    total_positives = int(ranked[TARGET].sum())
    metrics = {
        "test_average_precision": float(
            average_precision_score(ranked[TARGET], ranked["risk_score"])
        ),
        "baseline_average_precision": float(ranked[TARGET].mean()),
        "test_roc_auc": float(roc_auc_score(ranked[TARGET], ranked["risk_score"])),
        "precision_at_capacity": float(selected_labels.mean()),
        "recall_at_capacity": float(true_positives / total_positives),
        "alerts_reviewed": float(review_count),
        "test_alerts": float(len(ranked)),
        "test_fraud_rate": float(ranked[TARGET].mean()),
    }
    return ranked, metrics
