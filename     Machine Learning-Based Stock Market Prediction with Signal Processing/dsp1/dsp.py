# dspp.py — Robust DSP + ML Stock Prediction + 5-day Forecast
# -----------------------------------------------------------
# pip install numpy pandas matplotlib scipy scikit-learn yfinance PyWavelets joblib

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, filtfilt
import pywt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import yfinance as yf

# =========================
# Configuration
# =========================
TICKER   = os.getenv("TICKER", "IMAGICAA.NS")
PERIOD   = os.getenv("PERIOD", "5y")
INTERVAL = os.getenv("INTERVAL", "1d")
OUT_MODELS = "models"
OUT_PLOTS  = "outputs"
OUT_CSV    = "outputs/next_5day_forecast.csv"
os.makedirs(OUT_MODELS, exist_ok=True)
os.makedirs(OUT_PLOTS,  exist_ok=True)

# =========================
# Helpers
# =========================
def to1d(x):
    return np.asarray(x, dtype=float).reshape(-1)

def safe_mape(y_true, y_pred):
    y_true = to1d(y_true); y_pred = to1d(y_pred)
    with np.errstate(divide='ignore', invalid='ignore'):
        pct = np.abs((y_true - y_pred) / y_true) * 100.0
        pct = pct[np.isfinite(pct)]
        return float(np.mean(pct)) if pct.size else np.nan

def metrics(y_true, y_pred):
    y_true = to1d(y_true); y_pred = to1d(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    try:
        rmse = mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = safe_mape(y_true, y_pred)
    dir_acc = np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))) if len(y_true) > 1 else np.nan
    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "MAPE%": (None if pd.isna(mape) else round(float(mape), 3)),
        "DirAcc": (None if pd.isna(dir_acc) else round(float(dir_acc), 3))
    }

def plot_series(dates, series_list, labels, title, path):
    plt.figure(figsize=(12,5))
    for s, lab in zip(series_list, labels):
        plt.plot(dates, to1d(s), label=lab)
    plt.title(title); plt.xlabel("Date"); plt.ylabel("Price"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=140, bbox_inches="tight"); plt.close()

# =========================
# DSP (pad-safe, 1D-safe)
# =========================
def moving_average(series, window):
    series = to1d(series)
    return pd.Series(series).rolling(window=window, min_periods=1).mean().values

def butter_lowpass_filter(data, cutoff=0.04, fs=1.0, order=3):
    data = to1d(data)
    if np.isnan(data).any():
        data = pd.Series(data).interpolate(limit_direction='both').values
    if len(data) < 10:
        win = max(3, min(7, len(data))); return moving_average(data, win)

    nyq = 0.5*fs; normal_cutoff = cutoff/nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    default_padlen = 3 * (max(len(a), len(b)) - 1)
    if len(data) <= default_padlen + 3:
        win = max(5, min(11, len(data))); return moving_average(data, win)

    padlen = min(default_padlen, max(1, len(data)-2))
    try:
        return filtfilt(b, a, data, padlen=padlen)
    except Exception:
        win = max(5, min(11, len(data))); return moving_average(data, win)

def wavelet_denoise(signal, wavelet="db4", level=4):
    signal = to1d(signal)
    if len(signal) < 8: return signal.copy()
    w = pywt.Wavelet(wavelet)
    max_level = pywt.dwt_max_level(len(signal), w.dec_len)
    level = max(1, min(level, max_level)) if max_level > 0 else 1
    coeffs = pywt.wavedec(signal, wavelet, mode="symmetric", level=level)
    sigma  = (np.median(np.abs(coeffs[-1])) / 0.6745) if len(coeffs[-1]) else 0.0
    uth    = sigma * np.sqrt(2 * np.log(max(len(signal), 2)))
    coeffs = [pywt.threshold(c, value=uth, mode="soft") for c in coeffs]
    rec    = pywt.waverec(coeffs, wavelet, mode="symmetric")
    return to1d(rec)[:len(signal)]

# =========================
# Data
# =========================
def fetch_data(ticker=TICKER, period=PERIOD, interval=INTERVAL):
    print(f"Downloading {ticker} ...")
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty or "Close" not in df.columns:
        raise RuntimeError("No data fetched. Check ticker/period/internet.")
    df = df[["Close"]].rename(columns={"Close":"price"}).dropna().copy()
    df.index = pd.to_datetime(df.index)
    return df

# =========================
# Features
# =========================
def build_features(df_price: pd.DataFrame) -> pd.DataFrame:
    out = df_price.copy()
    price = pd.Series(to1d(out["price"].values), index=out.index, name="price")

    butter = pd.Series(to1d(butter_lowpass_filter(price.values)), index=out.index, name="butter")
    wave   = pd.Series(to1d(wavelet_denoise(price.values)),      index=out.index, name="wavelet")
    out = pd.concat([price, butter, wave], axis=1)

    out["ma7"]  = price.rolling(7,  min_periods=1).mean()
    out["ma21"] = price.rolling(21, min_periods=1).mean()
    out["ret1"] = price.pct_change(1)
    out["resid_wave"] = pd.Series(to1d(out["price"].to_numpy() - out["wavelet"].to_numpy()), index=out.index)
    out["lag1"] = out["price"].shift(1)
    out["lag2"] = out["price"].shift(2)
    out["lag3"] = out["price"].shift(3)

    vals = price.values - np.mean(price.values)
    if len(vals) > 4:
        P1 = np.abs(np.fft.fft(vals)[np.fft.fftfreq(len(vals), d=1.0) > 0]) / len(vals)
        out["spec_top1_amp"]    = float(np.max(P1)) if len(P1) else 0.0
        out["spec_total_power"] = float(np.sum(P1**2)) if len(P1) else 0.0
    else:
        out["spec_top1_amp"] = 0.0; out["spec_total_power"] = 0.0

    return out.dropna().copy()

# =========================
# 5-day iterative forecaster
# =========================
def predict_next_k(model, last_row: pd.DataFrame, k=5):
    """
    Iteratively predicts k future prices using the trained model and
    updates only features we can safely roll forward:
      - price, lag1/lag2/lag3, ma7, ma21, ret1
    We keep butter/wavelet/resid/spec_* fixed to their last known values
    (approximation for short-horizon forecasts).
    """
    preds = []
    row = last_row.copy()

    for _ in range(k):
        yhat = float(model.predict(row)[0])
        preds.append(yhat)

        # values we need from current row to update moving features
        prev_price = float(row["price"].iloc[0])

        # update autoregressive basics
        row.loc[:, "lag3"] = row["lag2"].iloc[0]
        row.loc[:, "lag2"] = row["lag1"].iloc[0]
        row.loc[:, "lag1"] = yhat
        row.loc[:, "price"] = yhat

        # rolling means (online update approximations)
        row.loc[:, "ma7"]  = (row["ma7"].iloc[0]  * 6 + yhat) / 7.0
        row.loc[:, "ma21"] = (row["ma21"].iloc[0] * 20 + yhat) / 21.0

        # return based on previous price
        row.loc[:, "ret1"] = (yhat / prev_price) - 1.0 if prev_price != 0 else 0.0

        # keep DSP/spectral summaries constant over 5-day horizon (simple, stable)
        # butter/wavelet/resid_wave/spec_* left unchanged

    return preds

# =========================
# Main
# =========================
def main():
    # 1) Fetch
    df = fetch_data(TICKER, PERIOD, INTERVAL)
    if len(df) < 60:
        print("[INFO] Data short (<60). Refetching with period='5y' ...")
        df = fetch_data(TICKER, "5y", INTERVAL)
    if len(df) < 20:
        raise RuntimeError("Series still too short. Try another ticker or longer period.")

    plot_series(df.index, [df["price"]], ["Close"], f"{TICKER} Close", f"{OUT_PLOTS}/01_close.png")

    # 2) Features
    feat = build_features(df)
    plot_series(
        feat.index,
        [feat["price"], feat["ma7"], feat["ma21"], feat["butter"], feat["wavelet"]],
        ["Price","MA7","MA21","Butterworth","Wavelet"],
        "Price vs DSP Trends",
        f"{OUT_PLOTS}/02_trends.png"
    )

    # 3) Target
    feat["target"] = feat["price"].shift(-1)
    feat = feat.dropna().copy()

    FEATURES = [
        "price","butter","wavelet","ma7","ma21","ret1",
        "lag1","lag2","lag3","resid_wave","spec_top1_amp","spec_total_power"
    ]
    X = feat[FEATURES]; y = feat["target"]

    # 4) Split
    split_idx = int(len(feat) * 0.85)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # 5) Train
    lr = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(X_train, y_train)

    # 6) Evaluate
    pred_lr = lr.predict(X_test)
    pred_rf = rf.predict(X_test)
    print("\nLinear Regression:", metrics(y_test, pred_lr))
    print("Random Forest    :", metrics(y_test, pred_rf))

    plot_series(X_test.index, [y_test.values, pred_lr], ["Actual","LR Pred"], "Actual vs LR", f"{OUT_PLOTS}/03_actual_vs_lr.png")
    plot_series(X_test.index, [y_test.values, pred_rf], ["Actual","RF Pred"], "Actual vs RF", f"{OUT_PLOTS}/04_actual_vs_rf.png")

    fi = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    plt.figure(figsize=(12,5)); fi.plot(kind="bar", title="RF Feature Importances")
    plt.tight_layout(); plt.savefig(f"{OUT_PLOTS}/05_feature_importances.png", dpi=140, bbox_inches="tight"); plt.close()
    print("\nTop feature importances:\n", fi.head(10))

    # 7) Save models
    joblib.dump(lr, f"{OUT_MODELS}/lr_model.joblib")
    joblib.dump(rf, f"{OUT_MODELS}/rf_model.joblib")

    # 8) -------- NEXT 5-DAY FORECAST (integrated) --------
    last_row = X.iloc[[-1]].copy()                  # last available features (as DataFrame, shape (1, n))
    next5 = predict_next_k(rf, last_row, k=5)       # list of 5 floats

    # make business-day dates for next 5 days
    start_date = feat.index[-1]
    future_dates = pd.bdate_range(start=start_date, periods=6, inclusive="neither")[:5]

    forecast_df = pd.DataFrame({"date": future_dates, "predicted_price": next5})
    forecast_df.to_csv(OUT_CSV, index=False)

    print("\n📈 Predicted prices for next 5 business days:")
    for d, p in zip(future_dates, next5):
        print(f"{d.date()}: {p:.2f}")
    print(f"\nSaved to: {OUT_CSV}")

    print(f"\n✅ Done. Plots in '{OUT_PLOTS}/', models in '{OUT_MODELS}/'.\n")


if __name__ == "__main__":
    main()
