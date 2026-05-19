from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import yfinance as yf
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.utils import register_keras_serializable

app = Flask(__name__)

# ================== CUSTOM FUNCTION ==================

@register_keras_serializable()
def last_timestep(x):
    return x[:, -1, :]

# ================== LOAD MODEL (FIXED WAY) ==================

model = tf.keras.models.load_model(
    "tcn_stock_model (1) (1).h5",
    custom_objects={"last_timestep": last_timestep},
    compile=False   # 🔥 THIS FIXES YOUR ERROR
)

# Re-compile manually (optional but recommended)
model.compile(optimizer="adam", loss="mse")

# ================== CONSTANTS ==================

TIME_STEP = 60
FEATURES = ['Open', 'High', 'Low', 'Close', 'Volume']

# ================== ROUTES ==================

@app.route("/", methods=["GET", "POST"])
def index():
    predictions = None
    symbol = ""
    days = 10

    if request.method == "POST":
        symbol = request.form["symbol"]
        days = int(request.form["days"])

        # Fetch stock data
        df = yf.download(symbol, start="2012-01-01")
        df = df[FEATURES]

        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(df)

        temp_input = scaled[-TIME_STEP:].tolist()
        future_preds = []

        for _ in range(days):
            x = np.array(temp_input[-TIME_STEP:]).reshape(1, TIME_STEP, 5)
            yhat = model.predict(x, verbose=0)[0][0]
            temp_input.append([0, 0, 0, yhat, 0])
            future_preds.append(yhat)

        # Inverse scale Close price
        close_scaler = MinMaxScaler()
        close_scaler.min_ = scaler.min_[3]
        close_scaler.scale_ = scaler.scale_[3]

        predictions = close_scaler.inverse_transform(
            np.array(future_preds).reshape(-1, 1)
        ).flatten()

    return render_template(
        "index.html",
        predictions=predictions,
        symbol=symbol,
        days=days
    )

if __name__ == "__main__":
    app.run(debug=True)



