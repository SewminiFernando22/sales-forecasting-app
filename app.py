import streamlit as st
import pandas as pd
import numpy as np
import joblib
from prophet import Prophet
from prophet.serialize import model_from_json
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(page_title="Sales Forecasting App", layout="centered", initial_sidebar_state="collapsed")

# Custom CSS with high-contrast colors for visibility
st.markdown(
    """
    <style>
    .stApp {
        background-color: #34495e; /* Dark blue-gray background for contrast */
        color: #ecf0f1; /* Light gray text for visibility */
    }
    .main-header {
        text-align: center;
        font-size: 36px;
        font-weight: bold;
        color: #3498db; /* Bright blue header */
        margin-bottom: 30px;
        text-shadow: 1px 1px 2px rgba(0, 0, 0, 0.3);
    }
    .stButton>button {
        background-color: #e74c3c; /* Red button for visibility */
        color: #ecf0f1; /* Light text on button */
        border-radius: 10px;
        padding: 15px 30px;
        font-size: 18px;
        width: 200px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #c0392b; /* Darker red on hover */
        transform: translateY(-2px);
        box-shadow: 0 6px 8px rgba(0, 0, 0, 0.4);
    }
    .input-section {
        background-color: #2c3e50; /* Darker gray for form */
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        margin-top: 20px;
    }
    .stCheckbox label {
        color: #ecf0f1 !important; /* Light gray for checkbox labels */
        font-weight: bold; /* Bold for emphasis */
        background-color: transparent !important;
    }
    .stCheckbox > div > div {
        background-color: #2c3e50 !important; /* Match form background */
        border-color: #3498db !important; /* Bright blue border */
    }
    .stCheckbox [type="checkbox"]:checked + span {
        background-color: #27ae60 !important; /* Bright green checkmark */
        border-color: #27ae60 !important;
    }
    .stSuccess {
        color: #27ae60; /* Bright green for success */
        font-weight: bold;
    }
    .stError {
        color: #e74c3c; /* Bright red for errors */
        font-weight: bold;
    }
    .stMetric {
        background-color: #2c3e50; /* Dark gray for metrics */
        padding: 10px;
        border-radius: 5px;
        text-align: center;
        color: #ecf0f1; /* Light text in metrics */
    }
    .stSelectbox label, .stNumberInput label {
        color: #ecf0f1 !important; /* Light labels for all inputs */
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load models and scaler
@st.cache_data
def load_models():
    xgb_model = joblib.load('sales_forecast_model.pkl')
    scaler = joblib.load('scaler.pkl')
    with open('prophet_model.json', 'r') as fin:
        prophet_model = model_from_json(fin.read())
    return xgb_model, scaler, prophet_model

xgb_model, scaler, prophet_model = load_models()

# Main content with only the predict button initially
st.markdown('<div class="main-header">Sales Forecasting App</div>', unsafe_allow_html=True)
if 'show_form' not in st.session_state:
    st.session_state.show_form = False

# Predict button on main page
if st.button("Predict Sales", key="main_predict_button"):
    st.session_state.show_form = True

# Conditional form for inputs
if st.session_state.show_form:
    with st.expander("Enter Prediction Details", expanded=True):
        st.markdown('<div class="input-section">', unsafe_allow_html=True)
        model_choice = st.selectbox("Choose Model", ["XGBoost", "Prophet"], key="model_select")
        month = st.selectbox("Month", range(1, 13), key="month_select")
        quarter = st.selectbox("Quarter", range(1, 5), key="quarter_select")
        year = st.number_input("Year", min_value=2022, max_value=2030, value=2025, key="year_input")
        is_holiday = st.checkbox("Is Holiday Season?", key="holiday_check")
        promotion = st.checkbox("Promotion Active?", key="promo_check")
        sales_lag_1 = st.number_input("Previous Month Sales ($)", min_value=0.0, value=1000.0, key="sales_lag")
        if model_choice == "Prophet":
            date = st.date_input("Prediction Date", value=pd.to_datetime("2025-09-07"), key="date_picker")
        st.markdown('</div>', unsafe_allow_html=True)

        # Validate and predict
        if st.button("Submit Prediction", key="submit_button"):
            with st.spinner("Calculating prediction..."):
                if sales_lag_1 < 0:
                    st.error("Previous Month Sales cannot be negative. Please enter a valid value.")
                else:
                    if model_choice == "XGBoost":
                        input_data_xgb = pd.DataFrame({
                            'Month': [month],
                            'Quarter': [quarter],
                            'Year': [year],
                            'Is_Holiday': [int(is_holiday)],
                            'Promotion': [int(promotion)],
                            'Sales_Lag_1': [sales_lag_1]
                        })
                        input_data_xgb_scaled = scaler.transform(input_data_xgb)
                        prediction = xgb_model.predict(input_data_xgb_scaled)[0]
                        st.success(f"Predicted Sales (XGBoost): ${prediction:.2f}")
                        st.metric(label="Predicted Sales", value=f"${prediction:.2f}")
                        fig, ax = plt.subplots()
                        sns.lineplot(x=[1, 2], y=[sales_lag_1, prediction], ax=ax)
                        ax.set_title("Sales Trend (XGBoost)")
                        ax.set_xlabel("Time Step")
                        ax.set_ylabel("Sales ($)")
                        ax.tick_params(colors='#ecf0f1')  # Light text for plot
                        ax.set_facecolor('#34495e')  # Match app background
                        ax.title.set_color('#3498db')  # Blue title
                        ax.xaxis.label.set_color('#ecf0f1')
                        ax.yaxis.label.set_color('#ecf0f1')
                        st.pyplot(fig)
                    else:
                        input_data_prophet = pd.DataFrame({
                            'ds': [pd.to_datetime(date)],
                            'Promotion': [int(promotion)]
                        })
                        forecast = prophet_model.predict(input_data_prophet)
                        prediction = forecast['yhat'].iloc[0]
                        st.success(f"Predicted Sales (Prophet): ${prediction:.2f}")
                        st.metric(label="Predicted Sales", value=f"${prediction:.2f}")
                        fig, ax = plt.subplots()
                        sns.lineplot(x=[1, 2], y=[sales_lag_1 if sales_lag_1 else 0, prediction], ax=ax)
                        ax.set_title("Sales Trend (Prophet)")
                        ax.set_xlabel("Time Step")
                        ax.set_ylabel("Sales ($)")
                        ax.tick_params(colors='#ecf0f1')  # Light text for plot
                        ax.set_facecolor('#34495e')  # Match app background
                        ax.title.set_color('#3498db')  # Blue title
                        ax.xaxis.label.set_color('#ecf0f1')
                        ax.yaxis.label.set_color('#ecf0f1')
                        st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown('<p style="color:#ecf0f1; text-align:center;">Powered by Streamlit | Data: BigMart Sales Dataset | © 2025</p>', unsafe_allow_html=True)


