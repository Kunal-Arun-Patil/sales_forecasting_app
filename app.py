# -----------------------------
# Import Required Libraries
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA

# -----------------------------
# App Title
# -----------------------------
st.title("AI Powered Sales Forecasting System")

# -----------------------------
# Upload File
# -----------------------------
uploaded_file = st.file_uploader("Upload Sales Excel File", type=["xlsx"])

# -----------------------------
# If File is Uploaded
# -----------------------------
if uploaded_file is not None:
    
    # Read Excel File
    df = pd.read_excel(uploaded_file)
    
    st.subheader("Dataset Preview")
    st.write(df.head())

    # -----------------------------
    # Data Preprocessing
    # -----------------------------
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)

    # -----------------------------
    # Plot Sales Trend
    # -----------------------------
    st.subheader("Sales Trend")

    fig, ax = plt.subplots()
    ax.plot(df["Sales"])
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    st.pyplot(fig)

    # -----------------------------
    # Train ARIMA Model
    # -----------------------------
    model = ARIMA(df["Sales"], order=(5,1,0))
    model_fit = model.fit()

    # -----------------------------
    # Forecast Slider
    # -----------------------------
    days = st.slider("Select Days to Forecast", 7, 60, 30)

    # -----------------------------
    # Make Prediction
    # -----------------------------
    future = model_fit.forecast(steps=days)

    st.subheader("Future Sales Prediction")
    st.write(future)

    # -----------------------------
    # Plot Forecast
    # -----------------------------
    fig2, ax2 = plt.subplots()
    ax2.plot(df.index, df["Sales"], label="Historical Sales")
    ax2.plot(future.index, future, label="Predicted Sales")
    ax2.legend()
    st.pyplot(fig2)
