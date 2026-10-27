# Vendor Invoice Intelligence System

**Freight Cost Prediction & Invoice Risk Flagging**

## 📌 Table of Contents

- <a href="#project-overview">Project Overview</a>
- <a href="#business-objectives">Business Objectives</a>
- <a href="#data-sources">Data Sources</a>
- <a href="#eda">Exploratory Data Analysis</a>
- <a href="#models-used">Models Used</a>
- <a href="#metrics">Evaluation Metrics</a>
- <a href="#application">Application</a>
- <a href="#project-structure">Project Structure</a>
- <a href="#how-to-run-this-project">How to Run This Project</a>
- <a href="#author--contact">Author & Contact</a>

---

<h2><a class="anchor" id="project-overview"></a>📌 Project Overview</h2>

This project implements an **end-to-end machine learning system** designed to support finance teams by:

1. **Predicting expected freight cost** for vendor invoices.
2. **Flagging high-risk invoices** that require manual review due to abnormal cost, freight, or operational patterns.

---

<h2><a class="anchor" id="business-objectives"></a>🎯 Business Objectives</h2>

### 1. Freight Cost Prediction (Regression)

Predict the expected freight cost for a vendor invoice using:

- Invoice quantity
- Invoice dollars

The predicted freight cost can be used to support:

- Budgeting
- Cost forecasting
- Vendor negotiations
- Financial planning

### 2. Invoice Manual Approval Flagging (Classification)

Identify invoices that may require **manual approval** based on abnormal:

- Invoice quantity
- Invoice dollars
- Freight cost
- Total item quantity
- Total item dollars

This helps finance teams detect potentially risky or unusual invoices before automatic approval.

---

<h2><a class="anchor" id="data-sources"></a>📊 Data Sources</h2>

The project uses vendor invoice data containing information related to:

- Invoice quantity
- Invoice dollars
- Freight
- Total item quantity
- Total item dollars

The data is used to train machine learning models for both regression and classification tasks.

---

<h2><a class="anchor" id="eda"></a>🔍 Exploratory Data Analysis</h2>

Exploratory Data Analysis (EDA) is performed to understand:

- Data distributions
- Relationships between variables
- Outliers
- Correlations
- Patterns in invoice and freight data

EDA helps identify important features before training the machine learning models.

---

<h2><a class="anchor" id="models-used"></a>🤖 Models Used</h2>

The project contains two machine learning models:

### Freight Cost Prediction

**Problem Type:** Regression

The model predicts the expected freight cost based on invoice-related features.

### Invoice Risk Flagging

**Problem Type:** Classification

The model predicts whether an invoice should be flagged for **manual approval**.

---

<h2><a class="anchor" id="metrics"></a>📈 Evaluation Metrics</h2>

### Regression Model

The freight prediction model can be evaluated using metrics such as:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Classification Model

The invoice risk classification model can be evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

<h2><a class="anchor" id="application"></a>🖥️ Application</h2>

The project includes a **Streamlit web application** that provides an interactive interface for both predictions.

### Freight Cost Prediction

Users can enter:

- Quantity
- Invoice Dollars

The application then predicts the expected freight cost.

### Invoice Manual Approval Prediction

Users can enter:

- Invoice Quantity
- Freight Cost
- Invoice Dollars
- Total Item Quantity
- Total Item Dollars
- Total Brands
- Days from PO to Invoice

The application evaluates the invoice and determines whether it is:

- **Safe for Auto-Approval**
- **Requires Manual Approval**

---

<h2><a class="anchor" id="project-structure"></a>📁 Project Structure</h2>

```text
Vendor-Invoice-Intelligence-System/
│
├── data/
│   └── vendor_invoice_data.csv
│
├── models/
│   ├── predict_freight.pkl
│   └── predict_flag_invoice.pkl
│
├── inference/
│   ├── predict_freight.py
│   └── predict_invoice_flag.py
│
├── notebooks/
│   ├── EDA.ipynb
│   ├── train_freight.ipynb
│   └── train_invoice_flag.ipynb
│
├── app.py
├── requirements.txt
└── README.md