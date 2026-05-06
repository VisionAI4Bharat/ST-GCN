import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from model.stgcn import STGCN

# -----------------------------
# Load JOINT dataset
# -----------------------------
X = np.load("X_joint.npy")
Y = np.load("Y.npy")

print("Joint data:", X.shape)

# -----------------------------
# Split
# -----------------------------
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Build model
# -----------------------------
model = STGCN()

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -----------------------------
# Train
# -----------------------------
model.fit(
    X_train,
    Y_train,
    epochs=10,
    batch_size=16,
    validation_data=(X_test, Y_test)
)

# -----------------------------
# Save
# -----------------------------
model.save("joint_model")

print("\nJoint model saved!")