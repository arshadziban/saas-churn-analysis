"""
SaaS Customer Churn Prediction Dashboard

A Streamlit application for analyzing customer churn patterns and predicting
churn risk for individual customers using machine learning.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from typing import Dict, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================
# CONFIGURATION CONSTANTS
# =========================
DATA_PATH = 'data/cleaned_customers.csv'
MODEL_PATH = 'model/xgb_model.pkl'
PAGE_TITLE = "SaaS Churn Dashboard"
PAGE_ICON = None

# Feature engineering constants
TENURE_BINS = [0, 12, 24, 48, 60, 100]
TENURE_LABELS = [0, 1, 2, 3, 4]
TENURE_THRESHOLD = 12

# Categorical mappings
BINARY_FEATURES = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
SERVICE_FEATURES = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup',
                   'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']

# =========================
# PAGE CONFIGURATION
# =========================
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("SaaS Customer Churn Dashboard")

# =========================
# DATA & MODEL LOADING
# =========================
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Load customer data from CSV file."""
    try:
        data = pd.read_csv(path)
        logger.info(f"Data loaded successfully: {data.shape[0]} records, {data.shape[1]} features")
        return data
    except FileNotFoundError:
        st.error(f"Data file not found: {path}")
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        st.stop()

@st.cache_data
def load_model(path: str):
    """Load trained machine learning model."""
    try:
        model = joblib.load(path)
        logger.info("Model loaded successfully")
        return model
    except FileNotFoundError:
        st.error(f"Model file not found: {path}")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        st.stop()

# Load data and model
df = load_data(DATA_PATH)
model = load_model(MODEL_PATH)

# =========================
# KEY PERFORMANCE INDICATORS
# =========================
def display_kpis(data: pd.DataFrame) -> None:
    """Display key performance indicators about the customer base."""
    churn_rate = data['Churn'].mean()
    total_customers = len(data)
    revenue_at_risk = data[data['Churn'] == 1]['MonthlyCharges'].sum()
    avg_monthly_revenue = data['MonthlyCharges'].mean()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Churn Rate", f"{churn_rate:.2%}", 
                 delta=f"{churn_rate*100:.1f}%", delta_color="inverse")
    with col2:
        st.metric("Total Customers", f"{total_customers:,}")
    with col3:
        st.metric("Revenue at Risk", f"${revenue_at_risk:,.0f}")
    with col4:
        st.metric("Avg Monthly Revenue", f"${avg_monthly_revenue:.2f}")

display_kpis(df)

# =========================
# DATA VISUALIZATIONS
# =========================
def plot_churn_distribution(data: pd.DataFrame) -> None:
    """Display the distribution of churn across the customer base."""
    st.subheader("Churn Distribution")
    
    fig, ax = plt.subplots(figsize=(8, 5))
    churn_counts = data['Churn'].value_counts()
    churn_counts.index = ['No Churn', 'Churn']
    churn_counts.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
    ax.set_title("Customer Churn Distribution", fontsize=14, fontweight='bold')
    ax.set_xlabel("Churn Status")
    ax.set_ylabel("Number of Customers")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    st.pyplot(fig)

def plot_tenure_analysis(data: pd.DataFrame) -> None:
    """Display tenure distribution by churn status."""
    st.subheader("Tenure vs Churn")
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(data[data['Churn'] == 0]['tenure'], bins=30, alpha=0.6, 
            label='No Churn', color='#2ecc71')
    ax.hist(data[data['Churn'] == 1]['tenure'], bins=30, alpha=0.6, 
            label='Churn', color='#e74c3c')
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Frequency")
    ax.set_title("Customer Tenure Distribution by Churn Status", 
                fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)

def plot_feature_importance(model_obj, features) -> None:
    """Display top 10 important features for churn prediction."""
    st.subheader("Top Churn Drivers")
    
    importance = model_obj.feature_importances_
    feat_imp = pd.DataFrame({
        'Feature': features,
        'Importance': importance
    }).sort_values(by='Importance', ascending=False).head(10)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(feat_imp['Feature'], feat_imp['Importance'], color='#3498db')
    ax.set_xlabel("Importance Score")
    ax.set_title("Top 10 Features Contributing to Churn", fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig)

# Display visualizations
plot_churn_distribution(df)
plot_tenure_analysis(df)
plot_feature_importance(model, df.drop('Churn', axis=1).columns)

# =========================
# CUSTOMER CHURN PREDICTION
# =========================
def preprocess_input(input_dict: Dict[str, Any], reference_df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess user input to match the training data format.
    
    Applies the same transformations used during model training:
    - Binary encoding for Yes/No features
    - Categorical consolidation for service features
    - One-hot encoding for categorical variables
    - Feature engineering (tenure groups, high charges flag, long-term flag)
    
    Args:
        input_dict: Dictionary containing user input values
        reference_df: Original training dataframe for reference statistics
        
    Returns:
        Preprocessed dataframe with all expected model features
        
    Raises:
        ValueError: If required features are missing or invalid
    """
    try:
        # Create dataframe from input
        temp_df = pd.DataFrame([input_dict])
        
        # Convert binary Yes/No columns to 0/1
        for col in BINARY_FEATURES:
            if col in temp_df.columns:
                temp_df[col] = temp_df[col].map({'Yes': 1, 'No': 0})
        
        # Consolidate service categories (convert 'No service' to 'No')
        for col in SERVICE_FEATURES:
            if col in temp_df.columns:
                temp_df[col] = temp_df[col].replace({
                    'No internet service': 'No',
                    'No phone service': 'No'
                })
        
        # Apply one-hot encoding (same as training)
        temp_df = pd.get_dummies(temp_df, drop_first=True)
        
        # Create engineered features
        temp_df['tenure_group'] = pd.cut(
            temp_df['tenure'],
            bins=TENURE_BINS,
            labels=TENURE_LABELS
        ).astype(int)
        
        temp_df['high_charges'] = (
            temp_df['MonthlyCharges'] > reference_df['MonthlyCharges'].median()
        ).astype(int)
        
        temp_df['is_long_term'] = (temp_df['tenure'] > TENURE_THRESHOLD).astype(int)
        
        # Get expected feature columns (exclude 'Churn')
        expected_cols = [col for col in reference_df.columns if col != 'Churn']
        
        # Ensure all expected columns exist (fill missing with 0)
        for col in expected_cols:
            if col not in temp_df.columns:
                temp_df[col] = 0
        
        # Select only expected columns in correct order
        return temp_df[expected_cols]
        
    except Exception as e:
        logger.error(f"Error preprocessing input: {str(e)}")
        raise ValueError(f"Failed to preprocess input data: {str(e)}")

def make_prediction(model_obj, input_df: pd.DataFrame) -> tuple:
    """
    Make churn prediction for preprocessed customer data.
    
    Args:
        model_obj: Trained XGBoost model
        input_df: Preprocessed input features
        
    Returns:
        Tuple of (prediction, probability) where:
        - prediction: 1 for churn, 0 for no churn
        - probability: Probability of churn (0-1)
    """
    try:
        prediction = model_obj.predict(input_df)[0]
        probability = model_obj.predict_proba(input_df)[0][1]
        return prediction, probability
    except Exception as e:
        logger.error(f"Error making prediction: {str(e)}")
        raise ValueError(f"Failed to make prediction: {str(e)}")

# =========================
# PREDICTION INTERFACE
# =========================
st.subheader("Predict Customer Churn")
st.markdown("Enter customer details to predict churn risk:")

# Create input form
with st.form("customer_form"):
    # Demographics Section
    st.markdown("**Demographics**")
    col1, col2 = st.columns(2)
    
    with col1:
        senior_citizen = st.selectbox("Senior Citizen?", ["No", "Yes"])
        partner = st.selectbox("Partner?", ["No", "Yes"])
        dependents = st.selectbox("Dependents?", ["No", "Yes"])
        gender = st.selectbox("Gender", ["Male", "Female"])
    
    with col2:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=20)
        phone_service = st.selectbox("Phone Service?", ["No", "Yes"])
        paperless_billing = st.selectbox("Paperless Billing?", ["No", "Yes"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    
    # Charges Section
    st.markdown("**Billing Information**")
    col3, col4 = st.columns(2)
    
    with col3:
        monthly_charges = st.number_input(
            "Monthly Charges ($)", 
            min_value=0.0, 
            max_value=150.0, 
            value=65.0,
            step=0.01
        )
    
    with col4:
        total_charges = st.number_input(
            "Total Charges ($)", 
            min_value=0.0, 
            max_value=10000.0, 
            value=1300.0,
            step=0.01
        )
    
    # Contract & Payment
    st.markdown("**Contract & Payment**")
    col5, col6 = st.columns(2)
    
    with col5:
        contract = st.selectbox("Contract Type", 
                               ["Month-to-month", "One year", "Two year"])
    
    with col6:
        payment_method = st.selectbox("Payment Method", 
                                     ["Bank transfer (automatic)", 
                                      "Credit card (automatic)", 
                                      "Electronic check", 
                                      "Mailed check"])
    
    # Services Section
    st.markdown("**Additional Services**")
    col7, col8 = st.columns(2)
    
    with col7:
        online_security = st.selectbox("Online Security?", ["No", "Yes"])
        online_backup = st.selectbox("Online Backup?", ["No", "Yes"])
        device_protection = st.selectbox("Device Protection?", ["No", "Yes"])
        tech_support = st.selectbox("Tech Support?", ["No", "Yes"])
    
    with col8:
        streaming_tv = st.selectbox("Streaming TV?", ["No", "Yes"])
        streaming_movies = st.selectbox("Streaming Movies?", ["No", "Yes"])
        multiple_lines = st.selectbox("Multiple Lines?", ["No", "Yes"])
    
    # Submit button
    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

# Process prediction
if submitted:
    try:
        # Prepare input data
        input_data = {
            'SeniorCitizen': 1 if senior_citizen == 'Yes' else 0,
            'Partner': partner,
            'Dependents': dependents,
            'tenure': tenure,
            'PhoneService': phone_service,
            'PaperlessBilling': paperless_billing,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges,
            'gender': gender,
            'InternetService': internet_service,
            'Contract': contract,
            'OnlineSecurity': online_security,
            'OnlineBackup': online_backup,
            'DeviceProtection': device_protection,
            'TechSupport': tech_support,
            'StreamingTV': streaming_tv,
            'StreamingMovies': streaming_movies,
            'MultipleLines': multiple_lines,
            'PaymentMethod': payment_method
        }
        
        # Preprocess and predict
        input_df = preprocess_input(input_data, df)
        prediction, probability = make_prediction(model, input_df)
        
        # Display results
        st.markdown("---")
        st.markdown("**Prediction Result:**")
        
        if prediction == 1:
            st.warning("**HIGH RISK OF CHURN**")
            st.metric("Churn Probability", f"{probability:.2%}", 
                     delta=f"{(probability-0.5)*100:.1f}%" if probability > 0.5 else None,
                     delta_color="inverse")
            st.info(
                "**Recommendation:** Consider proactive customer retention strategies "
                "such as personalized offers, service improvements, or dedicated support."
            )
        else:
            st.success("**LOW RISK OF CHURN**")
            st.metric("Churn Probability", f"{probability:.2%}")
            st.info("**Recommendation:** Continue standard customer engagement practices.")
            
    except ValueError as e:
        st.error(f"Error: {str(e)}")
        logger.error(f"Prediction error: {str(e)}")
    except Exception as e:
        st.error("An unexpected error occurred. Please check your inputs and try again.")
        logger.error(f"Unexpected error: {str(e)}")