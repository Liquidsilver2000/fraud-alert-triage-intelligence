# Fraud Alert Triage & Investigation Intelligence

A local workbench for ranking fictional fraud alerts against a constrained analyst queue. The later-period holdout supports transparent triage evaluation without treating a score as a finding.

## Business problem and objectives

Investigators have finite review capacity and highly imbalanced alerts. This demonstration compares the ranking quality of a class-weighted supervised model with the prevalence baseline, then measures precision and recall at the selected capacity.

- Generate deterministic timestamped synthetic alert events.
- Train on the first 70% of events and score only the later 30%.
- Rank the holdout by model score and cap the queue by analyst capacity.
- Export synthetic events and ranked review results.

## Technical methodology and evaluation

A scaled logistic-regression model uses transaction amount, local hour, velocity, device mismatch, merchant risk, and prior alerts. The chronological holdout reports average precision, ROC-AUC, baseline average precision (holdout prevalence), and precision/recall at capacity. Risk scores are not calibrated probabilities. All results are computed at runtime.

## Architecture and technology

See [architecture.mmd](assets/diagrams/architecture.mmd). The app uses Python, pandas, NumPy, scikit-learn, Streamlit, and Plotly.

## Application screenshot

![Application screenshot](assets/screenshots/application.png)

*Overview: synthetic fraud-alert controls, review metrics, and alert-population distributions.*

![Data exploration](assets/screenshots/02_analytical_workflow.png)

*Data exploration: inspects the generated alert population and review priorities.*

## Repository structure

`app.py` contains the Streamlit UI; `src/model.py` creates data, trains, and evaluates the time-based queue; `tests/` checks chronology, reproducibility, and capacity; `docs/` contains project documentation and a model card.

## Installation and local execution

Use Python 3.11–3.13 in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

## Synthetic data, limitations, and responsible use

Every event, feature, timestamp, capacity, and label is fictional. A time split reduces temporal leakage but does not establish performance on real fraud. Class weighting changes score interpretation; there is no calibration claim. Do not block payments, accuse customers, or make adverse decisions from this demo. Human investigation and independent validation are required.

## Testing and quality checks

Run `pytest -q`, `ruff check .`, and `uv audit --locked`.

## Future enhancements

Add analyst feedback with leakage controls, delayed-label analysis, calibrated risk estimates, and cost-sensitive queue evaluation.

Author: Sital Nayee
