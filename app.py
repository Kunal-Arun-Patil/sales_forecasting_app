from flask import Flask, request, render_template_string, send_file
import pandas as pd
import io
import base64
import matplotlib

# Use a non-GUI backend for Vercel/serverless environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Powered Sales Forecasting System</title>
    <style>
        * { box-sizing: border-box; }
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
            background: linear-gradient(135deg, #1d4ed8, #7c3aed);
            color: white;
            padding: 30px;
            border-radius: 15px;
            margin-bottom: 25px;
        }
        .header h1 { margin: 0 0 10px; font-size: 32px; }
        .header p { margin: 0; font-size: 16px; }
        .card {
            background: white;
            padding: 25px;
            margin-bottom: 25px;
            border-radius: 15px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        }
        h2 { color: #1d4ed8; margin-top: 0; }
        input[type="file"], select, input[type="number"] {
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
        button:hover { background: #153eaa; }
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
        tr:hover { background: #f3f4f6; }
        .metrics {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 20px;
        }
        .metric {
            background: #f8fafc;
            border-left: 5px solid #1d4ed8;
            padding: 20px;
            border-radius: 10px;
        }
        .metric h3 { margin: 0; color: #555; font-size: 15px; }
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
        .download:hover { background: #15803d; }
        .footer {
            text-align: center;
            color: #666;
            padding: 20px;
        }
        .hint {
            color: #666;
            font-size: 14px;
            margin-top: -8px;
            margin-bottom: 15px;
        }
    </style>
</head>
<body>
<div class="container">

    <div class="header">
        <h1>📈 AI Powered Sales Forecasting System</h1>
        <p>Upload monthly sales data and generate future predictions using ARIMA.</p>
    </div>

    {% if error %}
    <div class="error">{{ error }}</div>
    {% endif %}

    {% if success %}
    <div class="success">{{ success }}</div>
    {% endif %}

    <div class="card">
        <h2>📁 Upload Sales Dataset</h2>
        <form method="POST" enctype="multipart/form-data">
            <label>Select CSV File</label>
            <input type="file" name="file" accept=".csv" required>
            <div class="hint">CSV must contain a column named <strong>month</strong> and at least one numeric column.</div>
            <button type="submit">🚀 Analyze & Forecast</button>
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
            <input type="hidden" name="action" value="forecast">
            <input type="hidden" name="csv_data" value="{{ csv_data }}">

            <label>Select Forecast Metric</label>
            <select name="selected_column" required>
                {% for column in columns %}
                <option value="{{ column }}">{{ column }}</option>
                {% endfor %}
            </select>

            <label>Number of Months to Forecast</label>
            <input type="number" name="months" min="1" max="12" value="3" required>

            <button type="submit">🔮 Generate Forecast</button>
        </form>
    </div>
    {% endif %}

    {% if historical_chart %}
    <div class="card">
        <h2>📊 Historical {{ selected_column }}</h2>
        <div class="chart">
            <img src="data:image/png;base64,{{ historical_chart }}" alt="Historical Chart">
        </div>
    </div>
    {% endif %}

    {% if forecast_table %}
    <div class="card">
        <h2>📈 Future {{ selected_column }} Prediction</h2>
        {{ forecast_table | safe }}
    </div>

    <div class="card">
        <h2>📊 Forecast Metrics</h2>
        <div class="metrics">
            <div class="metric">
                <h3>Average Forecast</h3>
                <p>{{ average_prediction }}</p>
            </div>
            <div class="metric">
                <h3>Total Forecast</h3>
                <p>{{ total_prediction }}</p>
            </div>
        </div>
    </div>

    <div class="card">
        <h2>🤖 ARIMA Model</h2>
        <div class="success">✅ ARIMA model trained successfully.</div>
        <p>Model: <strong>ARIMA(1, 1, 1)</strong></p>
        <p>Forecast period: <strong>{{ forecast_months }} months</strong></p>
    </div>

    <div class="card">
        <h2>📊 Historical vs Forecast</h2>
        <div class="chart">
            <img src="data:image/png;base64,{{ forecast_chart }}" alt="Forecast Chart">
        </div>
    </div>

    <div class="card">
        <h2>⬇️ Download Forecast</h2>
        <form method="POST" action="/download">
            <input type="hidden" name="forecast_csv" value="{{ forecast_csv_b64 }}">
            <button type="submit">Download Forecast CSV</button>
        </form>
    </div>
    {% endif %}

    <div class="footer">
        AI Powered Sales Forecasting System<br>
        Flask + ARIMA + Python
    </div>
</div>
</body>
</html>
"""


def create_chart(historical_data, forecast_data=None, title="Sales Forecast"):
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        historical_data.index,
        historical_data.values,
        marker="o",
        label="Historical"
    )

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
    plt.xticks(rotation=45)
    plt.tight_layout()

    image_buffer = io.BytesIO()
    plt.savefig(image_buffer, format="png", bbox_inches="tight")
    plt.close(fig)

    image_buffer.seek(0)
    return base64.b64encode(image_buffer.getvalue()).decode("utf-8")


def render_error(message, preview=None):
    return render_template_string(
        HTML_TEMPLATE,
        error=message,
        preview=preview
    )


@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "GET":
        return render_template_string(HTML_TEMPLATE)

    action = request.form.get("action")

    # STEP 1: Upload CSV
    if action != "forecast":
        uploaded_file = request.files.get("file")

        if uploaded_file is None or uploaded_file.filename == "":
            return render_error("❌ Please select a CSV file.")

        if not uploaded_file.filename.lower().endswith(".csv"):
            return render_error("❌ Only CSV files are supported.")

        try:
            df = pd.read_csv(uploaded_file)

            if df.empty:
                return render_error("❌ The uploaded CSV is empty.")

            df.columns = df.columns.astype(str).str.strip()

            preview = df.head(10).to_html(
                classes="table",
                index=False,
                border=0
            )

            if "month" not in df.columns:
                return render_error(
                    "❌ 'month' column not found. Your CSV must contain a column named 'month'.",
                    preview
                )

            df["month"] = pd.to_datetime(
                df["month"],
                errors="coerce"
            )

            df = df.dropna(subset=["month"])

            if df.empty:
                return render_error(
                    "❌ No valid dates were found in the 'month' column.",
                    preview
                )

            numeric_columns = []

            for column in df.columns:
                if column == "month":
                    continue

                converted = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

                if converted.notna().any():
                    numeric_columns.append(column)

            if not numeric_columns:
                return render_error(
                    "❌ No numeric forecasting columns found.",
                    preview
                )

            csv_data = df.to_csv(index=False)

            return render_template_string(
                HTML_TEMPLATE,
                success="✅ Dataset uploaded successfully. Select a metric to forecast.",
                preview=preview,
                columns=numeric_columns,
                csv_data=csv_data
            )

        except Exception as e:
            return render_error(f"❌ Could not read CSV file: {e}")

    # STEP 2: Forecast
    try:
        selected_column = request.form.get("selected_column")
        csv_data = request.form.get("csv_data")
        forecast_months = int(request.form.get("months", 3))

        if not selected_column:
            return render_error("❌ Please select a forecasting metric.")

        if not csv_data:
            return render_error(
                "❌ Dataset information was lost. Please upload the CSV again."
            )

        if forecast_months < 1 or forecast_months > 12:
            return render_error(
                "❌ Forecast period must be between 1 and 12 months."
            )

        df = pd.read_csv(io.StringIO(csv_data))
        df.columns = df.columns.astype(str).str.strip()

        if "month" not in df.columns:
            return render_error("❌ 'month' column is missing.")

        if selected_column not in df.columns:
            return render_error("❌ Selected forecasting column was not found.")

        df["month"] = pd.to_datetime(
            df["month"],
            errors="coerce"
        )

        df[selected_column] = pd.to_numeric(
            df[selected_column],
            errors="coerce"
        )

        data = df[["month", selected_column]].dropna()

        if data.empty:
            return render_error(
                "❌ No valid data is available for forecasting."
            )

        data = (
            data.sort_values("month")
            .groupby("month")[selected_column]
            .mean()
        )

        if len(data) < 3:
            return render_error(
                "❌ At least 3 months of valid data are required for forecasting."
            )

        historical_chart = create_chart(
            data,
            title=f"Historical {selected_column}"
        )

        model = ARIMA(
            data,
            order=(1, 1, 1)
        )

        model_fit = model.fit()

        forecast = model_fit.forecast(
            steps=forecast_months
        )

        last_month = data.index.max()

        future_dates = pd.date_range(
            start=last_month + pd.DateOffset(months=1),
            periods=forecast_months,
            freq="MS"
        )

        forecast_df = pd.DataFrame({
            "Month": future_dates,
            f"Predicted {selected_column}": forecast.values
        })

        forecast_df.set_index("Month", inplace=True)

        forecast_table = (
            forecast_df
            .round(2)
            .reset_index()
            .to_html(index=False, border=0)
        )

        forecast_values = forecast_df[
            f"Predicted {selected_column}"
        ]

        average_prediction = f"{forecast_values.mean():,.2f}"
        total_prediction = f"{forecast_values.sum():,.2f}"

        forecast_chart = create_chart(
            data,
            forecast_values,
            title=f"{selected_column}: Historical vs Forecast"
        )

        forecast_csv_b64 = base64.b64encode(
            forecast_df.to_csv().encode("utf-8")
        ).decode("utf-8")

        return render_template_string(
            HTML_TEMPLATE,
            success="✅ Forecast generated successfully.",
            selected_column=selected_column,
            forecast_months=forecast_months,
            historical_chart=historical_chart,
            forecast_chart=forecast_chart,
            forecast_table=forecast_table,
            average_prediction=average_prediction,
            total_prediction=total_prediction,
            forecast_csv_b64=forecast_csv_b64
        )

    except Exception as e:
        return render_error(f"❌ Forecasting failed: {e}")


@app.route("/download", methods=["POST"])
def download():
    forecast_csv_b64 = request.form.get("forecast_csv")

    if not forecast_csv_b64:
        return "No forecast available. Generate a forecast first.", 404

    try:
        forecast_csv = base64.b64decode(forecast_csv_b64)

        return send_file(
            io.BytesIO(forecast_csv),
            mimetype="text/csv",
            as_attachment=True,
            download_name="sales_forecast.csv"
        )
    except Exception:
        return "Could not prepare the forecast file.", 400


# Vercel uses the Flask application object.
application = app


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )