# ============================================================
# SIMPLE DNN FOR POLYNOMIAL FUNCTION APPROXIMATION
# y = 5x^3 - 10x^2 - 20x + 10
# ============================================================

# ---------- IMPORT LIBRARIES ----------
# numpy  -> for array + math operations
# matplotlib -> for plotting graphs
# tensorflow.keras -> for building neural network

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ============================================================
# STEP 1 — GENERATE DATA
# ============================================================

# We generate many x values between -20 and +20
# Think of this like:
# for(int i=0;i<n;i++) x[i] = random(-20,20);

NUM_SAMPLES = 5000

# uniform random numbers in range [-20,20]
x = np.random.uniform(-20, 20, NUM_SAMPLES)

# polynomial function
# y = 5x^3 - 10x^2 - 20x + 10
y = 5*(x**3) - 10*(x**2) - 20*x + 10


# reshape to column vectors
# (important for neural network input format)
x = x.reshape(-1,1)
y = y.reshape(-1,1)


# ============================================================
# STEP 2 — NORMALIZE DATA BETWEEN [-1,1]
# ============================================================

# Neural networks train better when values are small
# Formula:
# x_norm = 2*(x - min)/(max-min) - 1

def normalize(data):
    min_val = np.min(data)
    max_val = np.max(data)

    # store for later denormalization if needed
    norm = 2*(data - min_val)/(max_val - min_val) - 1

    return norm, min_val, max_val


x_norm, xmin, xmax = normalize(x)
y_norm, ymin, ymax = normalize(y)


# ============================================================
# STEP 3 — SPLIT DATA
# ============================================================

# 5% test
# 5% validation
# 90% training

# shuffle indices
indices = np.arange(NUM_SAMPLES)
np.random.shuffle(indices)

x_norm = x_norm[indices]
y_norm = y_norm[indices]

# calculate sizes
test_size = int(0.05 * NUM_SAMPLES)
val_size  = int(0.05 * NUM_SAMPLES)

# slicing arrays
x_test = x_norm[:test_size]
y_test = y_norm[:test_size]

x_val  = x_norm[test_size:test_size+val_size]
y_val  = y_norm[test_size:test_size+val_size]

x_train = x_norm[test_size+val_size:]
y_train = y_norm[test_size+val_size:]


# ============================================================
# STEP 4 — BUILD DNN MODEL
# ============================================================

# We use Sequential model (like stacking layers)

model = keras.Sequential([

    # input layer → 1 neuron (x value)
    layers.Dense(32, activation='relu', input_shape=(1,)),

    # hidden layer 1 → 32 neurons
    layers.Dense(64, activation='relu'),

    # hidden layer 2 → 64 neurons
    layers.Dense(128, activation='relu'),

    # output layer → 1 neuron (y value)
    layers.Dense(1)
])


# ============================================================
# STEP 5 — DISPLAY MODEL STRUCTURE + PARAMETERS
# ============================================================

print("\nMODEL SUMMARY\n")
model.summary()


# ============================================================
# STEP 6 — COMPILE MODEL
# ============================================================

# optimizer = Adam (best general purpose)
# loss = mean squared error (good for regression)
# metric = MAE (mean absolute error)

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)


# ============================================================
# STEP 7 — TRAIN MODEL
# ============================================================

# epochs = number of full training passes
EPOCHS = 150

history = model.fit(
    x_train,
    y_train,
    epochs=EPOCHS,
    validation_data=(x_val, y_val),
    verbose=1
)


# ============================================================
# STEP 8 — PLOT TRAINING VS VALIDATION CURVES
# ============================================================

# ----- LOSS GRAPH -----
plt.figure()
plt.plot(history.history['loss'], label="Training Loss")
plt.plot(history.history['val_loss'], label="Validation Loss")
plt.legend()
plt.title("Training vs Validation Error")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()


# ----- MAE GRAPH -----
plt.figure()
plt.plot(history.history['mae'], label="Training Accuracy")
plt.plot(history.history['val_mae'], label="Validation Accuracy")
plt.legend()
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("MAE")
plt.show()


# ============================================================
# STEP 9 — TEST SET EVALUATION
# ============================================================

test_loss, test_mae = model.evaluate(x_test, y_test)

print("\nTEST RESULTS")
print("Test Loss :", test_loss)
print("Test MAE  :", test_mae)


# ============================================================
# STEP 10 — PREDICTION VS TRUE GRAPH
# ============================================================

# predict y values for test inputs
y_pred = model.predict(x_test)

plt.figure()
plt.scatter(x_test, y_test, label="True Values")
plt.scatter(x_test, y_pred, label="Predictions")
plt.legend()
plt.title("Prediction vs True Values (Test Data)")
plt.xlabel("x")
plt.ylabel("y")
plt.show()


# ============================================================
# END PROGRAM
# ============================================================