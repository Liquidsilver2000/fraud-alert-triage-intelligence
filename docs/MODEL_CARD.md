# Model card — synthetic fraud-alert ranking

## Intended use

Demonstrate time-aware ranking of fictional alerts against a constrained analyst queue.

## Inappropriate use

Do not use to declare fraud, block a transaction, accuse a customer, or automate adverse action.

## Training data

Generated fictional features and a sampled imbalanced synthetic target. The first 70% of timestamps train the model; the later 30% is used only for holdout evaluation and queue ranking.

## Model and evaluation

Standardized features feed class-weighted logistic regression. Reported measures are holdout average precision, ROC-AUC, prevalence baseline, and precision/recall at selected queue capacity. The class-weighted output is a ranking score, not a calibrated probability.

## Limitations and ethical considerations

Synthetic data cannot represent real fraud patterns, label delays, investigator behavior, or financial harm. Performance may vary with prevalence and capacity. Investigators must review evidence independently; use requires governance, privacy, and external validation.
