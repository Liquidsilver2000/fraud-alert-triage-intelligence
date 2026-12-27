# Data dictionary

All records and outcomes are deterministic synthetic data.

| Field | Meaning |
|---|---|
| `alert_id` | Synthetic alert key |
| `event_time` | Synthetic UTC event timestamp; used only for ordering/split |
| `transaction_amount` | Fictional transaction amount |
| `local_hour` | Synthetic hour-of-day value |
| `velocity_1h` | Synthetic recent event count |
| `device_mismatch_score` | Simulated device consistency feature |
| `merchant_risk_score` | Simulated merchant-risk feature |
| `prior_alert_count` | Synthetic previous alert count |
| `synthetic_fraud` | Imbalanced sampled label, not a real fraud finding |
| `risk_score` | Uncalibrated model ranking score on later holdout |
| `queue_rank`, `selected_for_review` | Holdout ordering and capacity-limited selection |

No live transaction or customer data is read or stored.
