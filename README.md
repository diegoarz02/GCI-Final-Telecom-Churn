# GCI Final Assignment — Telecom Customer Churn: A Data-Driven Retention Proposal

Final capstone project for **GCI (Global Consumer Intelligence)**, the Data Science & AI program of the
[Matsuo-Iwasawa Laboratory, The University of Tokyo](https://weblab.t.u-tokyo.ac.jp/en/lecture/gci/).

**Brief.** Acting as an analyst on a proof-of-concept engagement for an anonymous wireless operator
("Company A", ~100k subscribers), turn raw usage and billing data into a *business proposal* with
quantified impact — not just a model. The deliverable is a recommendation the business can act on,
backed by exploratory analysis and a machine-learning model.

## Approach

1. **EDA** — class balance, a missingness policy, and a driver analysis comparing churners vs. stayers
   across equipment, usage, billing and service features.
2. **Feature engineering** — five business-meaningful features (handset-age buckets, a usage-decline
   flag, revenue intensity, complaint rate, dropped/blocked-call rate), each tied to a hypothesis.
3. **Modelling** — a most-frequent baseline, Logistic Regression, Random Forest and **XGBoost**, all
   on the same stratified split (`random_state=42`).
4. **Evaluation & interpretation** — ROC-AUC / precision / recall, confusion matrix, gain-based and
   SHAP feature importance, separating *actionable* levers from *non-actionable* descriptors.
5. **From model to proposal** — a transparent ROI model with named assumptions and a targeting-depth
   sweep.

## Key results

| Model | Accuracy | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Baseline (most-frequent) | 0.504 | 0.500 | — | — | — |
| Logistic Regression | 0.592 | 0.627 | 0.590 | 0.578 | 0.584 |
| Random Forest | 0.622 | 0.677 | 0.612 | 0.647 | 0.629 |
| **XGBoost (chosen)** | **0.635** | **0.691** | **0.629** | **0.639** | **0.634** |

Churn is genuinely hard to predict here (a near 50/50 target with weak per-customer signal), so the
model is used as a **ranking** tool. In the top decile of predicted risk, **~79% of customers really
do churn** (84% in the top 5%) — which is what makes targeted retention pay off.

## Business proposal

Targeting the **top 10% highest-risk customers** with a retention offer is expected to retain
**~2,400 customers per period**, for a **net impact of ~$0.5M** and a **~100% ROI** (about $2 of
retained margin per $1 spent) under the stated assumptions — well above untargeted outreach, and
scalable to deeper cutoffs as the offer is validated.

## Selected visualizations

**Which features separate churners from stayers**

![Driver separation](outputs/figures/fig_03_driver_separation.png)

**Retention campaign: net impact and ROI vs. targeting depth**

![ROI curve](outputs/figures/fig_10_roi_curve.png)

More figures and tables are in [`outputs/`](outputs/); every headline number is recorded in
[`outputs/findings.json`](outputs/findings.json).

## Repository structure

```
.
├── Diegoaaraujo24.ipynb        # the full analysis, end to end
├── requirements.txt
└── outputs/
    ├── figures/                # all charts (PNG, 150 dpi)
    ├── tables/                 # model comparison, ROI sweep, EDA tables (CSV)
    └── findings.json           # machine-readable summary of every key result
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook Diegoaaraujo24.ipynb
```

> **Data note.** The dataset (~100k customers × 100 columns, split across `Client.csv` and
> `Record.csv`) is provided by the GCI course under data-protection terms and is **not redistributed**
> in this repository. The notebook expects it under `./telecom/`. The committed notebook already
> contains all rendered outputs, so the analysis is fully readable without re-running it.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · Matplotlib · Seaborn

## Related

Other GCI work: [GCI World 2026 — NFL Draft Prediction](https://github.com/diegoarz02/GCI-Competition-NFL-Draft) (competition).

## Author

**Diego Araujo** — GCI World 2026, University of Tokyo (Matsuo-Iwasawa Lab).
