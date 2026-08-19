# -----------------------------
# Import Required Libraries
# -----------------------------
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Powered Sales Forecasting System",
    page_icon="📈",
    layout="wide"
)

# -----------------------------
# App Title
# -----------------------------
st.title("📈 AI Powered Sales Forecasting System")

st.write(
    "Upload a CSV file containing monthly data and "
    "select a value to forecast."
)

# -----------------------------
# Upload CSV
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

# -----------------------------
# If File Uploaded
# -----------------------------
if uploaded_file is not None:

    try:

        # -----------------------------
        # Read CSV
        # -----------------------------
        df = pd.read_csv(uploaded_file)

        # Remove extra spaces from column names
        df.columns = df.columns.str.strip()

        # -----------------------------
        # Dataset Preview
        # -----------------------------
        st.subheader("📋 Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # -----------------------------
        # Check Month Column
        # -----------------------------
        if "month" not in df.columns:

            st.error(
                "❌ 'month' column not found."
            )

            st.write(
                "Columns found in your CSV:"
            )

            st.write(
                df.columns.tolist()
            )

            st.stop()

        # -----------------------------
        # Convert Month
        # -----------------------------
        df["month"] = pd.to_datetime(
            df["month"],
            errors="coerce"
        )

        # -----------------------------
        # Find Numeric Columns
        # -----------------------------
        numeric_columns = [
            col for col in df.columns
            if col != "month"
            and pd.api.types.is_numeric_dtype(df[col])
        ]

        if not numeric_columns:

            st.error(
                "❌ No numeric forecasting columns found."
            )

            st.stop()

        # -----------------------------
        # Select Forecast Metric
        # -----------------------------
        st.subheader("🎯 Select Forecast Metric")

        selected_column = st.selectbox(
            "Choose what you want to forecast:",
            numeric_columns
        )

        # -----------------------------
        # Clean Selected Data
        # -----------------------------
        data = df[
            ["month", selected_column]
        ].copy()

        data[selected_column] = pd.to_numeric(
            data[selected_column],
            errors="coerce"
        )

        data = data.dropna()

        # Sort by month
        data = data.sort_values("month")

        # Remove duplicate months
        data = data.groupby(
            "month"
        )[selected_column].mean().reset_index()

        # Set month as index
        data.set_index(
            "month",
            inplace=True
        )

        # -----------------------------
        # Check Data
        # -----------------------------
        if len(data) < 10:

            st.warning(
                "⚠️ At least 10 months of data are "
                "recommended for ARIMA forecasting."
            )

        # -----------------------------
        # Historical Data
        # -----------------------------
        st.subheader(
            f"📊 Historical {selected_column}"
        )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.plot(
            data.index,
            data[selected_column],
            marker="o",
            label="Historical Data"
        )

        ax.set_xlabel("Month")
        ax.set_ylabel(selected_column)
        ax.set_title(
            f"Historical {selected_column}"
        )

        ax.legend()

        plt.xticks(rotation=45)
        plt.tight_layout()

        st.pyplot(fig)

        # -----------------------------
        # Forecast Period
        # -----------------------------
        st.subheader("🔮 Forecast Settings")

        months = st.slider(
            "Select number of months to forecast",
            min_value=1,
            max_value=12,
            value=3
        )

        # -----------------------------
        # ARIMA Model
        # -----------------------------
        st.subheader(
            "🤖 ARIMA Forecasting Model"
        )

        try:

            model = ARIMA(
                data[selected_column],
                order=(1, 1, 1)
            )

            model_fit = model.fit()

            st.success(
                "✅ ARIMA model trained successfully."
            )

        except Exception as e:

            st.error(
                f"❌ Model training failed: {e}"
            )

            st.stop()

        # -----------------------------
        # Forecast
        # -----------------------------
        forecast = model_fit.forecast(
            steps=months
        )

        # -----------------------------
        # Future Dates
        # -----------------------------
        last_month = data.index.max()

        future_dates = pd.date_range(
            start=last_month + pd.DateOffset(months=1),
            periods=months,
            freq="MS"
        )

        forecast_df = pd.DataFrame(
            {
                "Month": future_dates,
                f"Predicted {selected_column}": forecast.values
            }
        )

        forecast_df.set_index(
            "Month",
            inplace=True
        )

        # -----------------------------
        # Forecast Results
        # -----------------------------
        st.subheader(
            f"📈 Future {selected_column} Prediction"
        )

        st.dataframe(
            forecast_df,
            use_container_width=True
        )

        # -----------------------------
        # Metrics
        # -----------------------------
        average_prediction = forecast_df[
            f"Predicted {selected_column}"
        ].mean()

        total_prediction = forecast_df[
            f"Predicted {selected_column}"
        ].sum()

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Average Forecast",
                f"{average_prediction:,.2f}"
            )

        with col2:

            st.metric(
                "Total Forecast",
                f"{total_prediction:,.2f}"
            )

        # -----------------------------
        # Forecast Graph
        # -----------------------------
        st.subheader(
            "📊 Historical vs Forecast"
        )

        fig2, ax2 = plt.subplots(
            figsize=(10, 5)
        )

        # Historical
        ax2.plot(
            data.index,
            data[selected_column],
            marker="o",
            label="Historical"
        )

        # Forecast
        ax2.plot(
            forecast_df.index,
            forecast_df[
                f"Predicted {selected_column}"
            ],
            marker="o",
            linestyle="--",
            label="Forecast"
        )

        ax2.set_xlabel("Month")
        ax2.set_ylabel(selected_column)

        ax2.set_title(
            f"{selected_column}: Historical vs Forecast"
        )

        ax2.legend()

        plt.xticks(rotation=45)
        plt.tight_layout()

        st.pyplot(fig2)

        # -----------------------------
        # Download Forecast
        # -----------------------------
        csv_output = forecast_df.to_csv()

        st.download_button(
            label="⬇️ Download Forecast CSV",
            data=csv_output,
            file_name="sales_forecast.csv",
            mime="text/csv"
        )

    except Exception as e:

        st.error(
            f"❌ Something went wrong: {e}"
        )