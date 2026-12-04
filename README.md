# ChurnGuard – Customer Churn Prediction

**An end-to-end machine learning project for predicting customer churn and supporting data-driven customer retention decisions.**

ChurnGuard analyzes telecom customer information and estimates the probability of a customer discontinuing their service. It combines machine learning, model evaluation and an interactive Streamlit application to demonstrate how predictive analytics can support customer retention.

---

## Project Overview

Customer churn is a significant challenge for telecommunications companies. Identifying customers who may discontinue their services can help businesses take proactive steps towards improving customer retention.

The objective of ChurnGuard is to build and evaluate machine learning classification models that identify potential customer churn and present predictions through an interactive web application.

**Final Selected Model:** Tuned Logistic Regression  
**Problem Type:** Binary Classification  
**Application:** Streamlit

## Objectives

- Perform Exploratory Data Analysis (EDA) to understand customer behavior.
- Clean and preprocess the dataset.
- Build and compare multiple machine learning models.
- Improve model performance through hyperparameter tuning.
- Evaluate models using classification metrics.
- Interpret model results and identify the final model.
- Develop an interactive customer churn prediction application.
- Provide practical recommendations for customer retention.

## Dataset

**Dataset:** IBM Telco Customer Churn

| Attribute | Description |
|---|---|
| Total records | 7,043 customers |
| Original features | 33 columns |
| Target variable | `Churn` |
| Problem type | Binary Classification |

The dataset contains customer demographics, account information, subscribed services, billing details and churn status.

## Machine Learning Workflow

1. Problem Understanding
2. Data Loading and Inspection
3. Data Cleaning
4. Exploratory Data Analysis
5. Feature Engineering
6. Data Preprocessing
7. Train-Test Split
8. Model Training
9. Model Evaluation
10. Hyperparameter Tuning
11. Model Comparison
12. Final Model Selection
13. Model Saving
14. Streamlit Deployment

## Models Evaluated

The following classification algorithms were implemented and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Hyperparameter tuning was performed on Logistic Regression, Random Forest and XGBoost using GridSearchCV.

## Model Performance

The following table presents the reported holdout evaluation results for the selected model.

| Evaluation Metric | Tuned Logistic Regression |
|---|---:|
| Accuracy | 80.53% |
| Precision | 64.37% |
| Recall | 59.89% |
| F1-Score | 62.05% |
| ROC-AUC | 0.8427 |

### Final Model Selection

**Tuned Logistic Regression** was selected as the final model.

It achieved stronger accuracy, precision, recall and F1-score than Tuned XGBoost in the reported holdout comparison.

Tuned XGBoost achieved a slightly higher ROC-AUC of 0.8468, compared with 0.8427 for Tuned Logistic Regression.

The final selection reflects a balance of evaluation metrics and does not imply that Logistic Regression is universally the best algorithm for customer churn prediction.

## ChurnGuard Application

The Streamlit application provides four main sections:

### 1. Overview
- Project introduction
- Final model performance
- Summary of the customer churn prediction objective

### 2. Predict Churn
- Enter customer profile information.
- Provide account, contract, billing and service details.
- Generate a churn prediction.
- View the estimated probability of churn.

### 3. Model Insights
- Review holdout evaluation metrics.
- Understand the final model selection.

### 4. About Project
- Project objectives
- Dataset information
- Algorithms evaluated
- Technology stack
- Project limitations

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Model Persistence | Joblib |
| Web Application | Streamlit |
| Development Tools | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Project Structure

```text
Customer-Churn-Prediction/
│
├── app/
│   └── app.py
│
├── data/
│   └── Telco_customer_churn.xlsx
│
├── images/
│
├── models/
│
├── notebook/
│   ├── Churn predictionn.ipynb
│   ├── customer_churn_artifacts.pkl
│   ├── customer_churn_model.pkl
│   └── scaler.pkl
│
├── .gitignore
├── LICENSE
├── PROJECT_LOG.md
├── README.md
└── requirements.txt
```

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd Customer-Churn-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app/app.py
```

The application will open in your default web browser.

## Project Limitations

- The model is trained on a historical telecom customer dataset.
- Predictions represent estimated probabilities, not guaranteed customer outcomes.
- The application is a portfolio prototype and is not connected to a live telecom CRM.
- Retention recommendations are suggestions for human review, not experimentally validated interventions.
- Performance may vary when the model is applied to different customer populations or changing business conditions.

## Responsible Use

Churn predictions should support informed human decision-making. They should not be used as the sole basis for denying services, changing prices or treating customers differently.

## Future Improvements

- Evaluate model performance on newer customer datasets.
- Optimize prediction thresholds according to business objectives.
- Monitor model performance and potential data drift.
- Evaluate retention strategies using actual business outcomes.

---

## Author

**ChurnGuard – Customer Intelligence**

*Turning customer data into actionable churn insights.*

