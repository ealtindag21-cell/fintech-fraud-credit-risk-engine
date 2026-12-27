# European FinTech Payment Fraud & Risk Analytics Engine (SQL + Python + ML)

An end-to-end **Payment Fraud Detection & Risk Optimisation** project analysing **25,000 European card transactions (€7.21M total volume)** across **Ireland, the United Kingdom, the Netherlands, Germany, and Luxembourg**. Designed around real-world FinTech & payment processor workflows (Stripe, Adyen, Revolut, retail banking).

---

## Executive Summary

| Metric | Verified Result |
|---|---|
| **Transactions Analysed** | 25,000 European card payments (€7,206,666 volume) |
| **Baseline Fraud Exposure** | **3.82%** tx fraud rate (956 tx) · **€459,518** total fraud loss |
| **Imbalanced ML Model (Test Set, n = 5,000)** | **0.902 ROC-AUC** · **0.395 PR-AUC** (Cost-Sensitive L2 Logistic Regression) |
| **Optimal Risk Decision Threshold** | **0.26** (maximises Net Savings after €25 false-decline friction cost) |
| **Fraud Value Captured** | **79.3%** of fraudulent Euro volume blocked (**75.4%** fraud recall) |
| **Projected Net Portfolio Savings** | **€61,013** net test savings (**~€305,064** full-portfolio equivalent) |

---

## Key Analytics & Visualisations

### 1. Fraud Loss by Merchant Category & Channel Geography
Cross-border Card-Not-Present (online) transactions combined with high-ticket categories (Electronics, Travel & Airlines, Luxury Retail, Digital Goods) drive the vast majority of fraud Euro losses.

![Fraud Risk Patterns](outputs/01_fraud_risk_patterns.svg)

---

### 2. Cost-Sensitive Threshold Optimisation (Blocking Fraud vs. Customer Friction)
In real FinTech risk teams, maximising accuracy or blindly lowering thresholds destroys customer conversion via **false declines** (blocking legitimate cards). By modelling a **€25 false-decline cost** against blocked fraudulent Euro value, the optimal probability threshold (`0.26`) captures **79.3% of fraud losses** while maximising net financial benefit.

![ML Fraud ROI Curve](outputs/02_ml_fraud_roi_curve.svg)

---

## Repository Structure

```text
fintech-fraud-credit-risk-engine/
├── data/
│   └── fintech_transactions.csv     # 5,000-row sample CSV (full 25k SQLite DB built via script)
├── sql/
│   └── fraud_analysis.sql           # 6 SQL queries (MCC, CNP x Cross-Border, Velocity, Window Functions)
├── src/
│   └── run_fraud_engine.py          # Data generator, SQLite runner, ML scorer & SVG chart generator
├── outputs/
│   ├── 01_fraud_risk_patterns.svg
│   ├── 02_ml_fraud_roi_curve.svg
│   ├── summary_metrics.json
│   └── sql_results/                 # CSV exports of all 6 SQL queries
├── requirements.txt
└── README.md
```

## Run Locally

```bash
pip install -r requirements.txt
python3 src/run_fraud_engine.py
```

**Author:** Efe Altindag — BSc (Hons) Computer Science, University of the West of England (UWE Bristol)
