# Technical documentation

## Pipeline

1. Generate seed-controlled, timestamped, imbalanced synthetic alerts.
2. Sort chronologically; use the first 70% for training and the later 30% for evaluation.
3. Fit a standard scaler and class-weighted logistic regression on training features only.
4. Score the later period and sort by score; select `ceil(test rows × capacity)` alerts.
5. Report average precision, ROC-AUC, prevalence baseline, and precision/recall at capacity.

## Leakage controls

The timestamp is used only to order rows and establish the temporal split. The target and queue outputs are excluded from features. No later-period row or label enters training. The later holdout is retained as a backtest with synthetic labels.

## Local execution and tests

Install `requirements-dev.txt`, run `pytest -q`, and launch `streamlit run app.py`. All computations are local.
