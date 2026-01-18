# =========================================================
# FD001 HIGH-ACCURACY TRAINING PIPELINE
# =========================================================

import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, Bidirectional, LSTM,
    Dense, Dropout, SpatialDropout1D,
    Layer, LayerNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import RobustScaler
import joblib

# ================= CONFIG =================

WINDOW_SIZE = 50
BATCH_SIZE = 128
EPOCHS = 80
LEARNING_RATE = 3e-4
MAX_RUL = 125

TRAIN_PATH = "train_FD001.txt"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "fd001_best_model.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "fd001_scaler.save")

SENSOR_COLS = [
    "sensor_2","sensor_3","sensor_4",
    "sensor_7","sensor_9","sensor_11",
    "sensor_12","sensor_14","sensor_17"
]

DROP_SENSORS = [
    "sensor_1","sensor_5","sensor_10",
    "sensor_16","sensor_18","sensor_19"
]

# ================= LOAD DATA =================

df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None)
df.columns = (
    ["engine_id","cycle","altitude","mach","throttle"]
    + [f"sensor_{i}" for i in range(1,22)]
)
df.drop(columns=DROP_SENSORS, inplace=True)

# ================= PIECEWISE RUL =================

df["RUL"] = df.groupby("engine_id")["cycle"].transform("max") - df["cycle"]
df["RUL"] = df["RUL"].clip(upper=MAX_RUL)

df = df.sort_values(["engine_id","cycle"]).reset_index(drop=True)

# ================= SCALE =================

scaler = RobustScaler()
df[SENSOR_COLS] = scaler.fit_transform(df[SENSOR_COLS])

# ================= WINDOWING =================

def create_windows(df):
    X, y = [], []
    for _, g in df.groupby("engine_id"):
        data = g[SENSOR_COLS].values
        rul = g["RUL"].values
        for i in range(len(g) - WINDOW_SIZE + 1):
            X.append(data[i:i+WINDOW_SIZE])
            y.append(rul[i+WINDOW_SIZE-1])
    return np.array(X), np.array(y)

X, y = create_windows(df)
X = np.clip(X, -5, 5)

# ================= SPLIT =================

engine_ids = df.engine_id.unique()
train_ids = engine_ids[:80]
val_ids = engine_ids[80:]

def split_by_engine(df, X, y):
    tr, va = [], []
    idx = 0
    for eid, g in df.groupby("engine_id"):
        n = len(g) - WINDOW_SIZE + 1
        ids = list(range(idx, idx+n))
        (tr if eid in train_ids else va).extend(ids)
        idx += n
    return X[tr], X[va], y[tr], y[va]

X_train, X_val, y_train, y_val = split_by_engine(df, X, y)

# ================= ATTENTION =================

class TemporalAttention(Layer):
    def build(self, input_shape):
        '''
        it basically tells that we will be receivng the input shape of the model
        '''
        self.W = self.add_weight(
            shape=(input_shape[-1], input_shape[-1])
        )
        
        ''' w is bascally u can say a matrix or a table of numbers that the model will  learn out there, shape ofc(96,96). ebcause it will help us understand each time stamp how important this is.b is a bias or an adjustment value that is added later. decide vector decides the importance of as of which one to choose and which one wont 
        
        
        '''
        self.b = self.add_weight(
            shape=(input_shape[-1],)
        )
        self.u = self.add_weight(
            shape=(input_shape[-1], 1)
        )
        ''' basically here x is the input data and what this call fucntion does it will basically do a dot product of the weights and then add bias then us etan h which prevents the numbers from exploding like coming out from a range 
        
        
        '''

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, 1) + self.b)
        '''collaposes all the numbers into one fo them 
        
        '''
        weights = tf.nn.softmax(
            tf.tensordot(score, self.u, 1),
            axis=1
        )
        return tf.reduce_sum(weights * x, axis=1)
    
    '''lets undertsad with an example suppose we have a window size =3 and features 2 for  example
    x =
[
  [10,  8],   ← time step 1 (healthy)
  [ 6,  5],   ← time step 2 (starting degradation)
  [ 2,  1]    ← time step 3 (near failure)
]


the input shape here is input_shape = (3, 2)

now we are creating   a weight matrix 
W =
[
  [0.5, 0.1],
  [0.2, 0.7]
]

now we create a bias 
b = [0.1, -0.1]

now we want to create a judge importance out there
u =
[
  [1.0],
  [1.0]
]

apply the step
[10, 8] × W =
[
  10×0.5 + 8×0.2 ,
  10×0.1 + 8×0.7
]
=
[6.6, 6.6]

next operation
[6, 5] × W =
[
  6×0.5 + 5×0.2 ,
  6×0.1 + 5×0.7
]
=
[4.0, 4.1]

next operation the last one 
[2, 1] × W =
[
  2×0.5 + 1×0.2 ,
  2×0.1 + 1×0.7
]
=
[1.2, 0.9]

results after w
[
  [6.6, 6.6],
  [4.0, 4.1],
  [1.2, 0.9]
]


adding bias b 
[
  [6.7, 6.5],
  [4.1, 4.0],
  [1.3, 0.8]
]

then apply tanh 
tanh(6.7) ≈ 0.999
tanh(4.1) ≈ 0.999
tanh(1.3) ≈ 0.86
tanh(0.8) ≈ 0.66

now the score becomes 
score =
[
  [0.999, 0.999],
  [0.999, 0.999],
  [0.86 , 0.66 ]
]


now we have to collapse it into a number
u = [1.0, 1.0]

okay out here,
time step 1 → 0.999 + 0.999 = 1.998
time step 2 → 0.999 + 0.999 = 1.998
time step 3 → 0.86  + 0.66  = 1.52


how important is each step is now finally shown 
raw_scores = [1.998, 1.998, 1.52]


and then finally applyng softmax to convert the numbers int o wieghts
as softmax converts the numbers int o probabailties.
weights =
[
  0.39,
  0.39,
  0.22
]

add everything an du get finale output
    '''



def build_model():
    inp = Input(shape=(WINDOW_SIZE, len(SENSOR_COLS)))

    x = Conv1D(
        64, 3, padding="same", activation="relu",
        kernel_regularizer=l2(1e-4)
    )(inp)

    x = Conv1D(
        64, 5, padding="same", activation="relu",
        kernel_regularizer=l2(1e-4)
    )(x)

    x = SpatialDropout1D(0.3)(x)

    x = Bidirectional(
        LSTM(
            96,
            return_sequences=True,
            kernel_regularizer=l2(1e-4),
            recurrent_regularizer=l2(1e-4)
        )
    )(x)

    x = TemporalAttention()(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.3)(x)
    out = Dense(1)(x)

    model = Model(inp, out)
    model.compile(
        optimizer=Adam(
            learning_rate=LEARNING_RATE,
            clipnorm=1.0
        ),
        loss=tf.keras.losses.Huber(),
        metrics=[tf.keras.metrics.RootMeanSquaredError()]
    )
    return model

# ================= TRAIN =================

os.makedirs(MODEL_DIR, exist_ok=True)

K.clear_session()
model = build_model()

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[
        EarlyStopping(patience=12, restore_best_weights=True),
        ReduceLROnPlateau(patience=6, factor=0.5)
    ],
    verbose=1
)

model.save(MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("✅ HIGH-ACCURACY FD001 MODEL SAVED")
