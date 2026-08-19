# ============================================================
# AI POWERED SALES FORECASTING SYSTEM
# Flask + ARIMA + Pandas
# Vercel Compatible
# ============================================================

from flask import Flask, request, render_template_string, send_file
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import io
import base64
import matplotlib

# Use non-GUI backend for Vercel
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)


# ============================================================
# HTML TEMPLATE
# ============================================================

HTML_TEMPLATE = """
<!DOCTYPE html>

<html lang="en">

<head>

    <meta charset="UTF-8">

    <meta name="viewport"
          content="width=device-width, initial-scale=1.0">

    <title>AI Powered Sales Forecasting System</title>

    <style>

        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            font-family: Arial, sans-serif;
            background: #f4f7fb;
            color: #222;
        }

        .container {
            width: 90%;
            max-width: 1200px;
            margin: 30px auto;
        }

        .header {
            background: linear-gradient(
                135deg,
                #1d4ed8,
                #7c3aed
            );

            color: white;
            padding: 30px;
            border-radius: 15px;
            margin-bottom: 25px;
        }

        .header h1 {
            margin: 0 0 10px;
            font-size: 32px;
        }

        .header p {
            margin: 0;
            font-size: 16px;
        }

        .card {
            background: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 15px;
            box-shadow:
                0 4px 15px rgba(0,0,0,0.08);
        }

        h2 {
            color: #1d4ed8;
            margin-top: 0;
        }

        input[type="file"],
        select,
        input[type="number"] {
            width: 100%;
            padding: 12px;
            margin-top: 8px;
            margin-bottom: 15px;
            border: 1px solid #ccc;
            border-radius: 8px;
            font-size: 15px;
        }

        button {
            background: #1d4ed8;
            color: white;
            border: none;
            padding: 13px 25px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 16px;
        }

        button:hover {
            background: #153eaa;
        }

        .error {
            background: #fee2e2;
            color: #991b1b;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }

        .success {
            background: #dcfce7;
            color: #166534;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }

        .warning {
            background: #fef3c7;
            color: #92400e;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }

        th {
            background: #1d4ed8;
            color: white;
            padding: 12px;
            text-align: left;
        }

        td {
            padding: 10px;
            border-bottom: 1px solid #ddd;
        }

        tr:hover {
            background: #f3f4f6;
        }

        .metrics {
            display: grid;
            grid-template-columns:
                repeat(auto-fit, minmax(220px, 1fr));
            gap: 20px;
        }

        .metric {
            background: #f8fafc;
            border-left: 5px solid #1d4ed8;
            padding: 20px;
            border-radius: 10px;
        }

        .metric h3 {
            margin: 0;
            color: #555;
            font-size: 15px;
        }

        .metric p {
            font-size: 25px;
            font-weight: bold;
            margin: 10px 0 0;
            color: #1d4ed8;
        }

        .chart {
            width: 100%;
            overflow-x: auto;
        }

        .chart img {
            width: 100%;
            max-width: 1000px;
            display: block;
            margin: auto;
        }

        .download {
            display: inline-block;
            background: #16a34a;
            color: white;
            text-decoration: none;
            padding: 13px 20px;
            border-radius: 8px;
            margin-top: 10px;
        }

        .download:hover {
            background: #15803d;
        }

        .footer {
            text-align: center;
            color: #666;
            padding: 20px;
        }

    </style>

</head>


<body>

<div class="container">

    <div class="header">

        <h1>
            📈 AI Powered Sales Forecasting System
        </h1>

        <p>
            Upload monthly sales data and generate
            future predictions using ARIMA.
        </p>

    </div>


    {% if error %}

    <div class="error">
        {{ error }}
    </div>

    {% endif %}


    {% if success %}

    <div class="success">
        {{ success }}
    </div>

    {% endif %}


    <div class="card">

        <h2>📁 Upload Sales Dataset</h2>

        <form
            method="POST"
            enctype="multipart/form-data"
        >

            <label>
                Select CSV File
            </label>

            <input
                type="file"
                name="file"
                accept=".csv"
                required
            >

            <button type="submit">
                🚀 Analyze & Forecast
            </button>

        </form>

    </div>


    {% if preview %}

    <div class="card">

        <h2>📋 Dataset Preview</h2>

        {{ preview | safe }}

    </div>

    {% endif %}


    {% if columns %}

    <div class="card">

        <h2>🎯 Forecast Settings</h2>

        <form method="POST">

            <input
                type="hidden"
                name="action"
                value="forecast"
            >

            <input
                type="hidden"
                name="csv_data"
                value="{{ csv_data }}"
            >

            <label>
                Select Forecast Metric
            </label>

            <select
                name="selected_column"
                required
            >

                {% for column in columns %}

                <option value="{{ column }}">
                    {{ column }}
                </option>

                {% endfor %}

            </select>


            <label>
                Number of Months to Forecast
            </label>

            <input
                type="number"
                name="months"
                min="1"
                max="12"
                value="3"
                required
            >


            <button type="submit">
                🔮 Generate Forecast
            </button>

        </form>

    </div>

    {% endif %}


    {% if historical_chart %}

    <div class="card">

        <h2>
            📊 Historical {{ selected_column }}
        </h2>

        <div class="chart">

            <img
                src="data:image/png;base64,{{ historical_chart }}"
                alt="Historical Chart"
            >

        </div>

    </div>

    {% endif %}


    {% if forecast_table %}

    <div class="card">

        <h2>
            📈 Future {{ selected_column }} Prediction
        </h2>

        {{ forecast_table | safe }}

    </div>


    <div class="card">

        <h2>
            📊 Forecast Metrics
        </h2>

        <div class="metrics">

            <div class="metric">

                <h3>
                    Average Forecast
                </h3>

                <p>
                    {{ average_prediction }}
                </p>

            </div>


            <div class="metric">

                <h3>
                    Total Forecast
                </h3>

                <p>
                    {{ total_prediction }}
                </p>

            </div>

        </div>

    </div>


    <div class="card">

        <h2>
            🤖 ARIMA Model
        </h2>

        <div class="success">

            ✅ ARIMA model trained successfully.

        </div>

        <p>
            Model:
            <strong>ARIMA(1, 1, 1)</strong>
        </p>

        <p>
            Forecast period:
            <strong>{{ forecast_months }} months</strong>
        </p>

    </div>


    <div class="card">

        <h2>
            📊 Historical vs Forecast
        </h2>

        <div class="chart">

            <img
                src="data:image/png;base64,{{ forecast_chart }}"
                alt="Forecast Chart"
            >

        </div>

    </div>


    <div class="card">

        <h2>
            ⬇️ Download Forecast
        </h2>

        <a
            class="download"
            href="/download"
        >
            Download Forecast CSV
        </a>

    </div>

    {% endif %}


    <div class="footer">

        AI Powered Sales Forecasting System
        <br>
        Flask + ARIMA + Python

    </div>

</div>

</body>

</html>
"""


# ============================================================
# GLOBAL FORECAST DATA
# ============================================================

forecast_csv = None


# ============================================================
# CREATE CHART
# ============================================================

def create_chart(
    historical_data,
    forecast_data=None,
    title="Sales Forecast"
):

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    # Historical data
    ax.plot(
        historical_data.index,
        historical_data.values,
        marker="o",
        label="Historical"
    )

    # Forecast data
    if forecast_data is not None:

        ax.plot(
            forecast_data.index,
            forecast_data.values,
            marker="o",
            linestyle="--",
            label="Forecast"
        )

    ax.set_xlabel("Month")

    ax.set_ylabel("Value")

    ax.set_title(title)

    ax.legend()

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    # Save chart to memory
    image_buffer = io.BytesIO()

    plt.savefig(
        image_buffer,
        format="png",
        bbox_inches="tight"
    )

    plt.close(fig)

    image_buffer.seek(0)

    return base64.b64encode(
        image_buffer.getvalue()
    ).decode("utf-8")


# ============================================================
# HOME ROUTE
# ============================================================

@app.route(
    "/",
    methods=["GET", "POST"]
)
def home():

    global forecast_csv

    error = None
    success = None

    preview = None
    columns = None

    csv_data = None

    historical_chart = None
    forecast_chart = None

    forecast_table = None

    average_prediction = None
    total_prediction = None

    selected_column = None
    forecast_months = None


    # ========================================================
    # UPLOAD CSV
    # ========================================================

    if request.method == "POST":

        action = request.form.get(
            "action"
        )


        # ====================================================
        # FIRST STEP: UPLOAD FILE
        # ====================================================

        if action != "forecast":

            uploaded_file = request.files.get(
                "file"
            )

            if uploaded_file is None:

                error = "❌ Please upload a CSV file."

                return render_template_string(
                    HTML_TEMPLATE,
                    error=error
                )


            if uploaded_file.filename == "":

                error = "❌ No file selected."

                return render_template_string(
                    HTML_TEMPLATE,
                    error=error
                )


            try:

                # Read CSV
                df = pd.read_csv(
                    uploaded_file
                )

                # Clean column names
                df.columns = (
                    df.columns
                    .astype(str)
                    .str.strip()
                )


                # Preview
                preview = df.head(
                    10
                ).to_html(
                    classes="table",
                    index=False,
                    border=0
                )


                # Check month column
                if "month" not in df.columns:

                    error = (
                        "❌ 'month' column not found. "
                        "Your CSV must contain a column "
                        "named 'month'."
                    )

                    return render_template_string(
                        HTML_TEMPLATE,
                        error=error,
                        preview=preview
                    )


                # Convert month
                df["month"] = pd.to_datetime(
                    df["month"],
                    errors="coerce"
                )


                # Find numeric columns
                numeric_columns = []

                for column in df.columns:

                    if column == "month":

                        continue

                    converted = pd.to_numeric(
                        df[column],
                        errors="coerce"
                    )

                    if converted.notna().any():

                        numeric_columns.append(
                            column
                        )


                if not numeric_columns:

                    error = (
                        "❌ No numeric forecasting "
                        "columns found."
                    )

                    return render_template_string(
                        HTML_TEMPLATE,
                        error=error,
                        preview=preview
                    )


                # Store cleaned CSV
                csv_data = df.to_csv(
                    index=False
                )

                success = (
                    "✅ Dataset uploaded successfully. "
                    "Select a metric to forecast."
                )


                return render_template_string(
                    HTML_TEMPLATE,
                    success=success,
                    preview=preview,
                    columns=numeric_columns,
                    csv_data=csv_data
                )


            except Exception as e:

                error = (
                    f"❌ Could not read CSV file: {e}"
                )

                return render_template_string(
                    HTML_TEMPLATE,
                    error=error
                )


        # ====================================================
        # SECOND STEP: FORECAST
        # ====================================================

        else:

            try:

                selected_column = request.form.get(
                    "selected_column"
                )

                forecast_months = int(
                    request.form.get(
                        "months",
                        3
                    )
                )

                csv_data = request.form.get(
                    "csv_data"
                )


                if not csv_data:

                    error = (
                        "❌ Dataset information was lost. "
                        "Please upload the CSV again."
                    )

                    return render_template_string(
                        HTML_TEMPLATE,
                        error=error
                    )


                # Read stored CSV
                df = pd.read_csv(
                    io.StringIO(csv_data)
                )


                # Clean column names
                df.columns = (
                    df.columns
                    .astype(str)
                    .str.strip()
                )


                # Convert month
                df["month"] = pd.to_datetime(
                    df["month"],
                    errors="coerce"
                )


                # Convert selected column
                df[selected_column] = pd.to_numeric(
                    df[selected_column],
                    errors="coerce"
                )


                # Select required columns
                data = df[
                    [
                        "month",
                        selected_column
                    ]
                ].copy()


                # Remove missing data
                data = data.dropna()


                # Sort by month
                data = data.sort_values(
                    "month"
                )


                # Remove duplicate months
                data = (
                    data
                    .groupby("month")
                    [selected_column]
                    .mean()
                    .reset_index()
                )


                # Set index
                data.set_index(
                    "month",
                    inplace=True
                )


                # Check data
                if len(data) < 3:

                    error = (
                        "❌ At least 3 months of valid "
                        "data are required for forecasting."
                    )

                    return render_template_string(
                        HTML_TEMPLATE,
                        error=error
                    )


                # =================================================
                # HISTORICAL CHART
                # =================================================

                historical_chart = create_chart(
                    data[selected_column],
                    title=(
                        f"Historical "
                        f"{selected_column}"
                    )
                )


                # =================================================
                # ARIMA MODEL
                # =================================================

                model = ARIMA(
                    data[selected_column],
                    order=(1, 1, 1)
                )


                model_fit = model.fit()


                # =================================================
                # FORECAST
                # =================================================

                forecast = model_fit.forecast(
                    steps=forecast_months
                )


                # =================================================
                # FUTURE DATES
                # =================================================

                last_month = data.index.max()


                future_dates = pd.date_range(

                    start=(
                        last_month
                        + pd.DateOffset(
                            months=1
                        )
                    ),

                    periods=forecast_months,

                    freq="MS"
                )


                # =================================================
                # FORECAST DATAFRAME
                # =================================================

                forecast_df = pd.DataFrame(

                    {
                        "Month": future_dates,

                        f"Predicted "
                        f"{selected_column}":
                            forecast.values
                    }
                )


                forecast_df.set_index(
                    "Month",
                    inplace=True
                )


                # =================================================
                # DOWNLOAD DATA
                # =================================================

                forecast_csv = (
                    forecast_df
                    .to_csv()
                    .encode("utf-8")
                )


                # =================================================
                # FORECAST TABLE
                # =================================================

                forecast_table = (
                    forecast_df
                    .round(2)
                    .reset_index()
                    .to_html(
                        index=False,
                        border=0
                    )
                )


                # =================================================
                # METRICS
                # =================================================

                forecast_values = (
                    forecast_df[
                        f"Predicted "
                        f"{selected_column}"
                    ]
                )


                average_prediction = (
                    f"{forecast_values.mean():,.2f}"
                )


                total_prediction = (
                    f"{forecast_values.sum():,.2f}"
                )


                # =================================================
                # FORECAST CHART
                # =================================================

                forecast_chart = create_chart(

                    data[selected_column],

                    forecast_values,

                    title=(
                        f"{selected_column}: "
                        f"Historical vs Forecast"
                    )
                )


                success = (
                    "✅ Forecast generated successfully."
                )


                return render_template_string(

                    HTML_TEMPLATE,

                    success=success,

                    selected_column=(
                        selected_column
                    ),

                    forecast_months=(
                        forecast_months
                    ),

                    historical_chart=(
                        historical_chart
                    ),

                    forecast_chart=(
                        forecast_chart
                    ),

                    forecast_table=(
                        forecast_table
                    ),

                    average_prediction=(
                        average_prediction
                    ),

                    total_prediction=(
                        total_prediction
                    )
                )


            except Exception as e:

                error = (
                    f"❌ Forecasting failed: {e}"
                )

                return render_template_string(
                    HTML_TEMPLATE,
                    error=error
                )


    # ========================================================
    # GET REQUEST
    # ========================================================

    return render_template_string(
        HTML_TEMPLATE
    )


# ============================================================
# DOWNLOAD FORECAST
# ============================================================

@app.route(
    "/download"
)
def download():

    global forecast_csv

    if forecast_csv is None:

        return (
            "No forecast available. "
            "Generate a forecast first.",
            404
        )


    return send_file(

        io.BytesIO(
            forecast_csv
        ),

        mimetype="text/csv",

        as_attachment=True,

        download_name=(
            "sales_forecast.csv"
        )
    )


# ============================================================
# VERCEL ENTRY POINT
# ============================================================

application = app


# ============================================================
# LOCAL DEVELOPMENT
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )