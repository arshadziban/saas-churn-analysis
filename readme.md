📉 SaaS Customer Churn Analysis & Prediction

🚀 An end-to-end data analytics & machine learning project to analyze customer churn, identify key drivers, and predict high-risk customers using real-world SaaS-style data.

🎯 Project Objective

The goal of this project is to:

Predict customer churn using machine learning
Identify key factors driving churn
Help businesses reduce customer loss and improve retention
Deliver insights through an interactive dashboard
🧠 Problem Statement

Customer churn is a major challenge for SaaS businesses.

Retaining customers is significantly more cost-effective than acquiring new ones.

This project helps answer:

Which customers are likely to churn?
Why are they leaving?
What actions can reduce churn?
📊 Dataset
Telco Customer Churn Dataset (Kaggle)
~7,000 customers
20+ features including:
Tenure
Monthly Charges
Contract Type
Payment Method
🧱 Project Pipeline
1️⃣ Data Cleaning & Preparation
Removed unnecessary columns (customerID)
Converted data types (TotalCharges)
Handled missing values
Encoded categorical features
Created new features (tenure group, high charges, long-term flag)
2️⃣ Exploratory Data Analysis (EDA)
Analyzed churn distribution
Identified patterns across tenure and pricing
Compared churn across customer segments

📌 Key Insights:

Short-tenure customers churn more
High monthly charges increase churn risk
Month-to-month contracts are high-risk
3️⃣ Machine Learning Models
🔹 Logistic Regression
Baseline model with interpretability
🔹 XGBoost (Final Model)
Improved prediction performance

📊 Evaluation Metrics:

Accuracy
Precision / Recall
ROC-AUC Score
4️⃣ Model Explainability (SHAP)

Used SHAP to:

Explain model predictions
Identify key churn drivers

📌 Top Drivers:

Monthly Charges
Tenure
Contract Type
5️⃣ Customer Segmentation
Applied K-Means clustering
Identified different customer behavior groups
6️⃣ Interactive Dashboard (Streamlit)

📊 Features:

KPI metrics (churn rate, total customers, revenue at risk)
Churn visualization
Feature importance
Real-time churn prediction
⚙️ Tech Stack
Python: pandas, numpy
Visualization: matplotlib, seaborn
Machine Learning: scikit-learn, XGBoost
Explainability: SHAP
Dashboard: Streamlit
📁 Project Structure
saas-churn-analysis/
│
├── data/
├── notebooks/
├── dashboard/
│   └── app.py
├── model/
├── README.md
└── requirements.txt
🚀 How to Run
git clone https://github.com/your-username/saas-churn-analysis.git
cd saas-churn-analysis
pip install -r requirements.txt
cd dashboard
streamlit run app.py
💼 Business Impact
Detect high-risk customers early
Reduce churn through targeted strategies
Improve customer retention
🔮 Future Improvements
Add SQL-based analysis
Deploy model as API
Enhance dashboard interactivity