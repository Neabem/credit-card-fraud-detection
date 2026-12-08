# 🛡️ Real-Time Fintech Fraud Detection & Risk Scoring Engine
### Production Transaction Scoring with SQLite, Cost-Sensitive XGBoost, SHAP Explainability & Streamlit Serving

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP%20TreeExplainer-green.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Deployment-Streamlit%20Live-red.svg)](https://streamlit.io/)
[![Parity Verified](https://img.shields.io/badge/Numerical%20Parity-100%25%20Verified-brightgreen.svg)]()

---

## 📌 Problem Framing & Pipeline Summary

In card payment systems, transaction fraud detection comes down to an **asymmetric cost trade-off**:

* **False Negatives (Missed Fraud):** Direct chargeback losses from unauthorized debits, card scheme penalties, and merchant attrition.
* **False Positives (False Alarms):** Legitimate transactions declined at checkout, causing lost sales and extra manual review work.

Standard accuracy misleads under class imbalance (1% to 15% fraud base rates): a dummy classifier that predicts all clean (`0`) scores 85% to 99% accuracy while catching zero fraud.

This repo contains the fraud scoring pipeline and Streamlit app:
1. **SQL Extraction:** Joining transaction logs with merchant risk tiers in SQLite (`fintech_fraud.db`).
2. **Leak-Free Preprocessing:** Isolated `ColumnTransformer` fit strictly on the stratified training split.
3. **Gradient Boosting:** `XGBClassifier` trained on tabular transaction signals.
4. **Threshold Calibration:** Tuning the decision cutoff from 0.50 down to 0.30 around explicit error costs.
5. **Explainability (SHAP):** Game-theoretic Shapley attributions for regulatory audit trails (CBN/NDPR/GDPR) and per-row dispute checks.
6. **Serving:** Serialized `joblib` pipeline bundle and interactive Streamlit app (`fraud_app.py`).

---

## 🏗️ System Architecture Flow

```mermaid
flowchart TD
    DB[("SQLite Database\nfintech_fraud.db\n(transactions + merchants)")] -->|SQL Join & Extraction| DF["Pandas DataFrame\n(3,000 Transactions)"]
    DF --> SPLIT["Stratified Split\n(75% Train / 25% Test Vault)"]
    SPLIT -->|Fit Only on Train| PIPE["ColumnTransformer Pipeline\n(OneHotEncoder + Passthrough)"]
    PIPE -->|Processed Feature Matrix| XGB["XGBClassifier\n(100 Trees, Depth 4, lr=0.08)"]
    XGB --> EVAL["Model Diagnostics\n• ROC-AUC: 0.9293\n• PR-AUC: 0.7928"]
    EVAL --> CALIB["Threshold Calibration\n(0.50 Cutoff -> 0.30 Operating Threshold)"]
    CALIB --> SHAP["SHAP TreeExplainer\n• Global Beeswarm Dynamics\n• Local Transaction Waterfalls"]
    SHAP --> BUNDLE["Atomic Artifact Serialization\n(joblib.dump: preprocessor + model + threshold)"]
    BUNDLE --> APP["Streamlit Real-Time Risk Engine\n(fraud_app.py)"]
```

---

## 🗄️ Database Schema & Feature Matrix

The relational database (`fintech_fraud.db`) contains two tables normalized on `merchant_id`:

```mermaid
erDiagram
    merchants ||--o{ transactions : routes
    merchants {
        int merchant_id PK
        text merchant_name
        text merchant_category
        text merchant_risk_tier
    }
    transactions {
        int txn_id PK
        int customer_id
        int merchant_id FK
        int customer_tenure_months
        real txn_amount
        real distance_from_home_km
        int hour_of_day
        text device_type
        int is_international
        int failed_pin_attempts
        int is_fraud
    }
```

### Telemetry Signals Used for Real-Time Inference:
* `customer_tenure_months` (int): Number of months the account has been active (mule / burner account indicator).
* `txn_amount` (float): Transaction value in USD.
* `distance_from_home_km` (float): Geographic deviation from customer's primary registered billing coordinate.
* `hour_of_day` (int): Transaction timestamp hour (0-23) for nocturnal spending detection.
* `is_international` (binary): Cross-border card transaction indicator.
* `failed_pin_attempts` (int): Consecutive failed PIN entries at the terminal (brute-force indicator).
* `device_type` (categorical): Channel originating the authorization request (`Android`, `iOS`, `Web`).

---

## 📊 Model Evaluation & Quantitative Scorecard

Evaluation was performed against an unseen test vault of 750 stratified transactions (638 legitimate, 112 fraudulent).

### Discrimination Metrics:
* **Test Set ROC-AUC:** `0.9293`
* **Test Set PR-AUC (Average Precision):** `0.7928`

### Financial Cost Matrix & Operational Threshold Optimization:

Decision cutoffs in fraud systems come from the dollar cost of each error type instead of a default 0.50 split:
* **Cost of False Negative (`C_FN` - Missed Fraud):** Stolen transaction balance (sample mean `$790`) + card scheme dispute / chargeback processing fees (`$50`) = **`$840` per missed fraud**.
* **Cost of False Positive (`C_FP` - False Decline):** Operations desk review labor (`$25`) + lost merchant interchange revenue (`$15`) = **`$40` per false alarm**.
* **Asymmetry Ratio:** Missing fraud is **21 times more expensive** than a false decline (`$840` / `$40` = 21:1).

$$\text{Total Operational Loss} = (FN \times 840) + (FP \times 40)$$

| Operational Metric | Default Threshold (0.50) | Calibrated Operating Threshold (0.30) | Operational & Financial Impact |
| :--- | :---: | :---: | :--- |
| **True Positives (Caught Fraud)** | 62 | **70** | **+12.9% more fraudulent transactions intercepted** |
| **False Negatives (Missed Fraud)** | 50 | **42** | **16% reduction in unrecovered fraud chargebacks** |
| **Fraud Recall Rate** | 55.4% | **62.5%** | Higher fraud recall coverage |
| **Fraud Precision** | 89.9% | **76.9%** | Controlled false alarm rate for operations |
| **True Negatives** | 631 | 617 | Minimal impact on legitimate customer approvals |
| **False Positives** | 7 | 21 | Merchant friction strictly bounded at 3.3% of clean txns |
| **F1-Score (Fraud Class)** | 0.6851 | **0.6897** | Superior balance between recall and precision |
| **Total Operational Loss (USD)** | **`$42,280`** | **`$36,120`** | **`$6,160` Net Savings (14.6% Dollar Loss Reduction)** |

> **Financial Decision Rationale:** Tuning the threshold from `0.50` to `0.30` intercepts 8 additional fraudulent transactions, cutting direct chargeback loss from `$42,000` to `$35,280`. While false alarms add `$560` in review labor, the net financial savings is **`$6,160` across 750 transactions**, while keeping 96.7% of clean transactions approved instantly without friction. Lowering below 0.25 is rejected because customer friction and support review costs escalate rapidly.

---

## 🔍 Explainable AI (SHAP) & Forensic Governance

Payment systems regulated under NDPR, CBN consumer guidelines, or GDPR Article 22 cannot block cards without an auditable reason. Investigators need to know which exact inputs triggered an alert.

Tree split counts do not show risk direction or per-row impact, so I used SHAP (`shap.TreeExplainer`) to measure how each variable shifts predicted fraud odds across feature combinations:

### 1. Global Risk Drivers (SHAP Directional Beeswarm)
* **`failed_pin_attempts`:** The strongest single positive risk driver. High values (3-5 failed entries) push model log-odds aggressively toward fraud.
* **`customer_tenure_months`:** The strongest protective feature. Long account tenure (seasoned accounts) exerts strong negative SHAP attribution, protecting legitimate power users from false declines.
* **`txn_amount` & `distance_from_home_km`:** Exhibit non-linear compounding: high transaction amounts at high distances from the home coordinate exponentially amplify risk log-odds.

### 2. Local Transaction Forensics (Waterfall Audits)
* **Flagged Fraud Transaction (#high_risk):** A high-value transaction with 3 failed PIN attempts and cross-border routing was flagged with a **99.3% fraud probability**. The SHAP waterfall provides compliance officers with exact additive evidence (+0.82 from failed PINs, +0.65 from transaction amount).
* **Approved Clean Transaction (#low_risk):** A daytime transaction with 0 failed PINs and 36 months of account tenure scored a **0.08% fraud probability**, with tenure contributing -1.24 in negative attribution.

### 3. Known Data Limitation: Early-Tenure Sampling Bias
An audit of the underlying `fintech_fraud.db` training dataset (`3,000` transactions) via live SHAP waterfall inspection revealed a sampling bias in account tenure:
* **Data Gap (Months 1 to 5):** Legitimate transactions (`is_fraud = 0`) in the dataset begin at `customer_tenure_months = 6`. All `87` transactions recorded between months `1` and `5` are labeled fraudulent (`is_fraud = 1`), leaving zero legitimate early-tenure examples in training.
* **Model Impact:** Because XGBoost observes no clean transactions below 6 months, low tenure acts as an overly aggressive risk prior (for example, `customer_tenure_months = 1` contributes `+2.86` log-odds in SHAP attribution). As a result, a new customer in months 1 to 5 with a single failed PIN attempt on an otherwise normal local `$350` transaction scores `56.5%` fraud probability and triggers a review flag.
* **Production Remediation:** Before deploying to uncurated live traffic, the training set should be backfilled with legitimate transactions from accounts aged 1 to 5 months to recalibrate the baseline prior, and moderate risk scores (such as `30%` to `75%`) should route to step-up authentication (SMS OTP or biometric check) instead of a hard block.

---

## 💻 Interactive Streamlit Application (`fraud_app.py`)

I wrapped the serialized pipeline in `fraud_app.py` with Streamlit so analysts can score incoming transactions and inspect local SHAP waterfall plots live.

```bash
# Launch the risk engine
streamlit run fraud_app.py
```

### What `fraud_app.py` Includes:
* **Interactive Telemetry Sliders:** Adjust transaction amount, geo-distance, failed PIN entries, device type, hour of day, and cross-border status.
* **Real-Time Probability Meter:** Displays instant model risk percentage against the `0.30` operational threshold.
* **Automated Decision Routing:** Renders `✅ TRANSACTION APPROVED` or `🚨 FLAGGED FOR REVIEW`.
* **Dynamic SHAP Forensic Waterfall:** Automatically renders the exact additive breakdown explaining why that specific transaction was flagged or cleared.

---

## 🚀 Quickstart & Reproducibility

### 1. Clone the Repository
```bash
git clone https://github.com/Neabem/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Executed Notebook
Open [`Fintech_Fraud_Detection.ipynb`](Fintech_Fraud_Detection.ipynb) in JupyterLab or VS Code to inspect the SQL queries, model runs, and SHAP plots.

### 5. Launch the Web App
```bash
streamlit run fraud_app.py
```

---

## 📁 Repository Structure

```
credit-card-fraud-detection/
├── Fintech_Fraud_Detection.ipynb      # Complete 9-part production notebook (fully executed)
├── fraud_app.py                       # Real-time Streamlit risk engine & SHAP dashboard
├── fintech_fraud.db                   # Relational SQLite database (transactions + merchants)
├── fraud_detection_pipeline.joblib    # Serialized production pipeline (model + preprocessor)
├── requirements.txt                   # Environment dependencies
├── .gitignore                         # Build and cache exclusions
└── README.md                          # Production engineering documentation
```

---

## 👨‍💻 Author & Engineering Profile

**Omosaiye Nehemiah**  
* B.Tech Mathematics (Second Class Upper, CGPA 4.25/5.00), Federal University of Technology Owerri (FUTO)  
* Specialized in Machine Learning Systems, Asymmetric Risk Optimization, and Explainable AI (SHAP)  
* GitHub: [@Neabem](https://github.com/Neabem)
