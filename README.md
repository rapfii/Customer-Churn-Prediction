# 🔮 Customer Churn Prediction

> A Professional Machine Learning project that predicts customer churn based on historical demographic, subscription, and usage data. Built with LightGBM, scikit-learn, and FastAPI.

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6.0-00C853?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.12-009688?style=flat-square&logo=fastapi)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat-square&logo=scikitlearn)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> **Disclaimer:** This is a software/ML engineering portfolio project demonstrating MLOps, software engineering, and clean architecture principles.

---

## 🖼️ Visualizations

### 📈 ROC Curve
![ROC Curve](artifacts/roc_curve.png)

---

### 📋 Confusion Matrix
![Confusion Matrix](artifacts/confusion_matrix.png)

---

### 🔮 SHAP Summary Plot
![SHAP Summary](artifacts/shap_summary.png)

---

## ⚡ Key Results

- 🎯 **Test ROC-AUC:** 0.7575
- 📉 **Test F1-Score:** 0.6558
- 🌲 **Best Model:** LightGBM Classifier (GPU Accelerated)
- ⚖️ **Dataset Size:** 505,206 records (Train + Test)

---

## 📌 Project Overview

This project uses a tabular dataset of customer information to predict whether a customer will **CHURN** (1) or **NOT CHURN** (0) (binary classification).

The goal is to demonstrate a clean, end-to-end Machine Learning workflow — from a highly configurable data pipeline, robust model training with LightGBM, artifact serialization, SHAP explainability, and finally a deployed REST API.

---

## 🌍 Real-World Impact

This model demonstrates how machine learning can support:
- Proactive customer retention by identifying high-risk accounts.
- Business strategy formulation using SHAP values to understand why customers churn (e.g., support calls, payment delays).
- Automated decision-making in subscription-based businesses.

---

## 📈 Pipeline Execution & Results

Running the full pipeline produces a comprehensive output across training, evaluation, and live predictions. Below is the detailed breakdown of the project outcomes:

### 1. Data Loading & Configuration (`pipeline.py` & `config.yaml`)
- **Centralized Config**: Every tunable value lives in `config.yaml` — paths, LightGBM hyperparameters, random seeds, and feature groupings. Nothing is hardcoded.
- **Robust Preprocessing**: Applies Scikit-Learn `ColumnTransformer` with median imputation and standard scaling for numericals, and mode imputation with one-hot encoding for categoricals. 

### 2. Model Training (`train.py` & `model.py`)
- Trains a **LightGBM Classifier** natively built for tabular data.
- **GPU Acceleration**: Utilizes NVIDIA RTX 4050 (`device: "gpu"`) for hyper-efficient training on ~440K rows, completing in mere seconds.
- **Serialization**: Preprocessor and model are serialized separately via `joblib` to prevent data leakage.

### 3. Model Evaluation (`evaluate.py`)
- Outputs a detailed assessment on the unseen test set explicitly emphasizing model robustness:
  - **ROC-AUC:** 0.7575
  - **F1-Score:** 0.6558
  - **Accuracy:** 0.5034
- Automatically renders and saves crucial analytical graphics (with an elegant dark theme) into the `artifacts/` directory:
  - 📉 **ROC Curve:** Evaluates the ranking capability of the binary classifier.
  - 📋 **Confusion Matrix:** Illustrates the raw count of True Positives/Negatives.

### 4. SHAP Explainability (`explain.py`)
- **TreeExplainer:** Computes SHAP values efficiently on the test set.
- **Global Feature Importance:** Renders a beautiful dark-themed summary plot revealing the exact factors (e.g., Support Calls, Total Spend) driving customer churn.

### 5. Interactive Predictions (`api.py`)
- **FastAPI Backend:** Provides `/health` and `/predict` endpoints for high-performance inference.
- **Pydantic Validation:** Strictly types and validates incoming raw customer data before inference.

---

## 📊 Dataset Overview & Context

This project uses the public **Customer Churn Dataset**. The dataset is split into predefined training and testing CSV files.

- **Data Volume:** **~500,000** records and 10 predictive features.
- **Features:** Age, Tenure, Usage Frequency, Support Calls, Payment Delay, Total Spend, Last Interaction, Gender, Subscription Type, Contract Length.
- **Label Engineering:** `No Churn` (0), `Churn` (1)

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/rapfii/customer-churn-prediction
cd "Customer Churn Prediction"
```

### 2. Create a Virtual Environment *(Recommended)*
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Add the Dataset
Ensure the datasets are placed at `dataset/` with this exact structure:
```
dataset/
    customer_churn_dataset-training-master.csv
    customer_churn_dataset-testing-master.csv
```

---

## 🚀 How to Run

### Option A — Run the Full ML Pipeline
```bash
# Train the model, evaluate, and generate SHAP plots
python train.py
```
*(Check `config.yaml` to modify hyperparameters or toggle GPU acceleration)*

### Option B — Run the FastAPI Server
```bash
python -m src.api
```
Visit `http://localhost:8000/docs` for interactive API documentation and testing.

### Option C — Run via Docker
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

---

## 🗂️ Project Structure

```
Customer Churn Prediction/
│
├── dataset/                     ← Raw CSV data files
│
├── config.yaml                  ← Central configuration file
├── src/                         ← Core Python modules
│   ├── config.py                ← Pydantic validation for config.yaml
│   ├── pipeline.py              ← Data ingestion & ColumnTransformer
│   ├── model.py                 ← LightGBM wrapper & serialization
│   ├── evaluate.py              ← Metrics and custom dark-theme plots
│   ├── explain.py               ← SHAP feature importance
│   └── api.py                   ← FastAPI inference server
│
├── train.py                     ← Main training orchestrator
│
├── artifacts/                   ← Generated outputs
│   ├── preprocessor.joblib      ← Saved Scikit-Learn pipeline
│   ├── model.joblib             ← Saved LightGBM model
│   ├── metrics.json             ← JSON evaluation metrics
│   ├── roc_curve.png            ← ROC visualization
│   ├── confusion_matrix.png     ← Confusion matrix visualization
│   ├── shap_summary.png         ← SHAP summary plot
│   └── train.log                ← Execution logs
│
├── .gitignore                   
├── Dockerfile                   ← Containerization instructions
├── requirements.txt             ← Python dependencies
├── LICENSE                      
└── README.md                    ← Project documentation
```

---

## 🛠️ Technologies Used

| Tool | Purpose |
|---|---|
| `LightGBM` | Gradient boosting for tabular data |
| `scikit-learn` | Preprocessing and evaluation metrics |
| `SHAP` | Model interpretability and feature importance |
| `FastAPI` | High-performance REST API |
| `Pydantic` | Data validation and settings management |
| `matplotlib` | Data visualization & elegant plotting |
| `Docker` | Containerization for deployment |

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and share.

---

## 🙋 Author

**Rapfii**
- GitHub: https://github.com/rapfii
- LinkedIn: https://www.linkedin.com/in/raffi-khairan-hidayat

---

> ⭐ If you found this project helpful, consider giving it a star!
