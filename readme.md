# SaaS Customer Churn Analysis & Prediction
An end-to-end data analytics & machine learning project to analyze customer churn, identify key drivers and predict high-risk customers using real-world SaaS-style data.

## Project Objective
This project aims to:
- Predict customer churn using machine learning models
- Identify key factors driving churn in SaaS businesses
- Help businesses implement retention strategies for high-risk customers
- Deliver actionable insights through an interactive, real-time dashboard

## Problem Statement
Customer churn is a critical challenge for SaaS businesses. Retaining existing customers is significantly more cost-effective than acquiring new ones. This project provides data-driven answers to:
- Which customers are at high risk of churning?
- What are the primary drivers of customer churn?
- How can businesses proactively reduce churn and improve retention?
## Dataset

**Source:** [Telco Customer Churn Dataset (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn?utm_source)

- **Size:** ~7,000 customer records
- **Features:** 20+ attributes including:
  - Customer demographics (age, gender, dependents)
  - Service subscriptions (internet, phone, streaming)
  - Account information (tenure, contract type, charges)
  - Payment method and billing preferences

## Project Pipeline

### 1. Data Cleaning & Preparation
- Removed unnecessary columns (customerID)
- Converted data types (TotalCharges from string to numeric)
- Handled missing/invalid values
- Encoded categorical features using one-hot encoding
- Created engineered features:
  - `tenure_group`: Tenure segmented into 5 tiers (0-12, 12-24, 24-48, 48-60, 60+ months)
  - `high_charges`: Binary flag for above-median monthly charges
  - `is_long_term`: Binary flag for customers with tenure > 12 months

**Output:** `cleaned_customers.csv` (7,043 records, 26 features)

### 2. Exploratory Data Analysis (EDA)
- Analyzed churn distribution across the customer base
- Identified patterns between tenure and churn rates
- Examined pricing impact on customer retention
- Compared churn across customer segments and contract types

**Key Insights:**
- Short-tenure customers (< 12 months) have significantly higher churn rates
- Customers with high monthly charges are more likely to churn
- Month-to-month contracts show 3x higher churn than longer-term contracts
- Fiber optic internet users have higher churn than DSL users

### 3. Machine Learning Models
**Logistic Regression (Baseline)**
- Interpretable baseline model
- Features scaled using StandardScaler
- Provides probabilistic predictions

**XGBoost (Production Model)**
- Gradient boosting classifier (200 estimators, max_depth=5)
- Superior predictive performance
- Handles feature interactions automatically
- Provides feature importance rankings

**Evaluation Metrics:**
- Accuracy: Overall prediction correctness
- Precision & Recall: Balance between true positives and false positives
- ROC-AUC Score: Model discrimination ability
- Confusion Matrix: Detailed prediction breakdown

### 4. Feature Importance & Model Insights
**Top Churn Drivers (from XGBoost):**
1. Monthly Charges - Higher charges increase churn risk
2. Tenure - Newer customers (< 12 months) are more likely to churn
3. Contract Type - Month-to-month contracts have highest churn
4. Internet Service Type - Service quality impacts retention
5. Online Services - Customers with security/backup services churn less

**Feature importance visualization** is displayed in the dashboard for real-time model transparency.

*Note: SHAP analysis for individual prediction explanations is available in the model notebook.*
### 5. Interactive Dashboard (Streamlit)

**Dashboard Features:**
**KPI Metrics:**
- Churn Rate: Percentage of customers churned
- Total Customers: Size of customer base
- Revenue at Risk: Total charges lost due to churn
- Avg Monthly Revenue: Average revenue per customer

**Visualizations:**
- Churn Distribution: Bar chart showing churn vs. no-churn breakdown
- Tenure Analysis: Histogram comparing tenure of churned vs. retained customers
- Feature Importance: Top 10 features driving churn predictions

**Real-time Prediction:**
- Interactive form to input customer details
- Instant churn risk classification (HIGH/LOW)
- Churn probability score
- Contextual recommendations based on risk level
- Input sections: Demographics, Billing Info, Contract Details, Services

## Tech Stack
- **Data Processing:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Machine Learning:** scikit-learn, XGBoost
- **Model Serialization:** joblib
- **Dashboard:** Streamlit
- **Deployment:** Streamlit Cloud
- **Environment:** Python 3.11

## Project Structure

```
saas-churn-analysis/
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv    (Raw dataset)
│   ├── cleaned_customers.csv                     (Processed data)
│   ├── eda_summary.csv                           (EDA results)
│   └── requirements.txt
├── notebooks/
│   ├── data_cleaning.ipynb                       (Data preprocessing pipeline)
│   ├── eda.ipynb                                 (Exploratory analysis)
│   └── model.ipynb                               (Model training & evaluation)
├── dashboard/
│   └── app.py                                    (Streamlit application)
├── model/
│   ├── xgb_model.pkl                             (Trained XGBoost model)
│   └── scaler.pkl                                (Feature scaler)
├── README.md
└── requirements.txt
```

## Model Performance

**XGBoost Model Results:**
- Provides accurate churn predictions with strong ROC-AUC scores
- Successfully identifies key features driving churn decisions
- Ready for production use in customer retention workflows

**Dashboard Functionality:**
- Real-time predictions on new customer data
- Instant risk classification with actionable recommendations
- Comprehensive visualizations for stakeholder understanding

## Live Demo

Try the interactive dashboard: **[SaaS Churn Analysis Dashboard](https://saas-churn-analysis-e6sokcodsrqprznu83siwq.streamlit.app/)**

Visit the live app to:
- View real-time KPI metrics
- Explore churn patterns through visualizations
- Make instant churn predictions for any customer
- Understand key factors driving churn

## Business Impact

- **Early Detection:** Identify customers at risk of churning before they leave
- **Targeted Retention:** Focus retention efforts on high-risk customers with personalized offers
- **Revenue Protection:** Recover lost revenue by preventing churn
- **Data-Driven Decisions:** Understand which factors influence customer retention
- **Reduced Acquisition Costs:** Lower customer acquisition costs by improving retention

## Key Performance Indicators
- Overall Churn Rate: ~27% (important baseline for business)
- Model Accuracy: High precision for identifying at-risk customers
- Revenue at Risk: Real-time calculation of potential losses from churning customers

## Future Enhancements
- Add SHAP summary plots to dashboard for individual prediction explanations
- Implement customer segmentation (K-Means clustering) with behavioral profiles
- Build cohort analysis to track retention trends over time
- Create automated alerts for high-risk customer segments
- Deploy model as REST API for integration with CRM systems
- Add database integration for automated retraining pipeline
- Implement A/B testing framework for retention strategies
- Develop mobile-friendly dashboard interface