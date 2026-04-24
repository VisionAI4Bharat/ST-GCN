import yaml
import numpy as np
import tensorflow as tf
from model.stgcn import STGCN
from sklearn.model_selection import train_test_split

# -----------------------------
# Load config
# -----------------------------
with open("config/train.yaml") as f:
    config = yaml.safe_load(f)

# -----------------------------
# Load data
# -----------------------------
X = np.load("X.npy")
Y = np.load("Y.npy")

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2
)

# -----------------------------
# Build model
# -----------------------------
model = STGCN()

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=config["training"]["learning_rate"]
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Train
# -----------------------------
model.fit(
    X_train,
    Y_train,
    epochs=config["training"]["epochs"],
    batch_size=config["training"]["batch_size"],
    validation_data=(X_test, Y_test)
)

# -----------------------------
# Evaluate
# -----------------------------
loss, acc = model.evaluate(X_test, Y_test)
print(f"\nTest Accuracy: {acc:.4f}")

# -----------------------------
# Save model
# -----------------------------
model.save("stgcn_model")
print("Model saved!")