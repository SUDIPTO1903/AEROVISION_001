import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
from tensorflow.keras.layers import Layer

# ================= CONFIG =================

MODEL_PATH  = "models/fd001_best_model.keras"
SCALER_PATH = "models/fd001_scaler.save"
DATA_PATH   = "test_FD001.txt"

WINDOW_SIZE = 50
MAX_RUL = 125
ENSEMBLE_WINDOWS = 5
MIN_CONF = 0.55

SENSOR_COLS = [
    "sensor_2","sensor_3","sensor_4",
    "sensor_7","sensor_9","sensor_11",
    "sensor_12","sensor_14","sensor_17"
]

# ================= CUSTOM ATTENTION =================

class TemporalAttention(Layer):
    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], input_shape[-1]))
        self.b = self.add_weight(shape=(input_shape[-1],))
        self.u = self.add_weight(shape=(input_shape[-1], 1))

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        weights = tf.nn.softmax(tf.tensordot(score, self.u, axes=1), axis=1)
        return tf.reduce_sum(weights * x, axis=1)

# ================= LOAD MODEL & SCALER =================

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    custom_objects={"TemporalAttention": TemporalAttention}
)

scaler = joblib.load(SCALER_PATH)

# ================= LOAD DATA =================

df = pd.read_csv(DATA_PATH, sep=r"\s+", header=None)
df.columns = (
    ["engine_id","cycle","altitude","mach","throttle"]
    + [f"sensor_{i}" for i in range(1,22)]
)

# ================= USER INPUT =================

eid = int(input("Enter Engine ID: "))
eng = df[df.engine_id == eid].sort_values("cycle")

if eng.empty:
    print("❌ Invalid Engine ID")
    exit()

X_raw = eng[SENSOR_COLS].values
cycles = len(X_raw)

# ================= SMART WINDOW BUILDER (KEY FIX) =================

def build_window_progressive(X, end_idx):
    """
    Always returns a WINDOW_SIZE window.
    Early cycles are padded using MEAN of available history.
    """
    hist = X[:end_idx]

    if len(hist) >= WINDOW_SIZE:
        return hist[-WINDOW_SIZE:]

    # progressive padding using mean (NOT constant row)
    pad_len = WINDOW_SIZE - len(hist)
    pad_val = np.mean(hist, axis=0, keepdims=True)
    pad = np.repeat(pad_val, pad_len, axis=0)

    return np.vstack([pad, hist])

# ================= FINAL SINGLE PREDICTION (ENSEMBLE) =================

windows = []

if cycles >= 1:
    start_idx = max(1, cycles - ENSEMBLE_WINDOWS + 1)
    for i in range(start_idx, cycles + 1):
        window = build_window_progressive(X_raw, i)
        windows.append(window)

preds = []

for w in windows:
    w_df = pd.DataFrame(w, columns=SENSOR_COLS)
    w_scaled = scaler.transform(w_df)
    w_scaled = np.clip(w_scaled, -5, 5)
    w_scaled = w_scaled.reshape(1, WINDOW_SIZE, len(SENSOR_COLS))
    preds.append(float(model.predict(w_scaled, verbose=0)[0][0]))

preds = np.array(preds)

mean_rul = preds.mean()
std_rul = preds.std()

# ================= STABILIZATION =================

early_factor = min(1.0, cycles / 100)
mean_rul = mean_rul * early_factor + mean_rul * (1 - early_factor) * 0.85
mean_rul = np.clip(mean_rul, 0, MAX_RUL)

conf = max(MIN_CONF, 1.0 - (std_rul / MAX_RUL))
health = (mean_rul / MAX_RUL) * 100

# ================= PER-CYCLE HISTORY (ALL CYCLES) =================

history = []

for i in range(1, cycles + 1):

    window = build_window_progressive(X_raw, i)

    w_df = pd.DataFrame(window, columns=SENSOR_COLS)
    w_scaled = scaler.transform(w_df)
    w_scaled = np.clip(w_scaled, -5, 5)
    w_scaled = w_scaled.reshape(1, WINDOW_SIZE, len(SENSOR_COLS))

    pred = float(model.predict(w_scaled, verbose=0)[0][0])
    pred = np.clip(pred, 0, MAX_RUL)

    history.append({
        "cycle": i,
        "predicted_rul": pred,
        "health": (pred / MAX_RUL) * 100
    })

hist_df = pd.DataFrame(history)
csv_path = f"engine_{eid}_health_history.csv"
hist_df.to_csv(csv_path, index=False)

# ================= OUTPUT =================

print("\n========== FD001 SMART PREDICTION ==========")
print(f"Engine ID          : {eid}")
print(f"Cycles Observed    : {cycles}")
print(f"Predicted RUL      : {mean_rul:.2f}")
print(f"Health (%)         : {health:.2f}")
print(f"Confidence Score   : {conf*100:.1f}%")
print(f"CSV Saved          : {csv_path}")
print("===========================================\n")
