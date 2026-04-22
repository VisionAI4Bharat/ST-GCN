import tensorflow as tf
import tensorflow_hub as hub
import cv2
import numpy as np

# -----------------------------
# Load trained ST-GCN model
# -----------------------------
model = tf.keras.models.load_model("stgcn_model")

# -----------------------------
# Load MoveNet
# -----------------------------
movenet_model = hub.load("https://tfhub.dev/google/movenet/singlepose/lightning/4")
movenet = movenet_model.signatures['serving_default']

# -----------------------------
# Preprocess
# -----------------------------
def preprocess(frame):
    img = cv2.resize(frame, (192,192))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0)
    return tf.convert_to_tensor(img, dtype=tf.int32)

# -----------------------------
# Get keypoints
# -----------------------------
def get_keypoints(frame):
    outputs = movenet(input=preprocess(frame))
    return outputs['output_0'].numpy()[0][0]   # (17,3)

# -----------------------------
# Video input
# -----------------------------
cap = cv2.VideoCapture("Walking While Using Phone .mp4")

sequence = []
sequence_preds = []

SEQUENCE_LENGTH = 30

print("\n🚀 Starting prediction...\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    kp = get_keypoints(frame)
    sequence.append(kp)

    if len(sequence) == SEQUENCE_LENGTH:
        seq = np.array(sequence)

        # -----------------------------
        # SAME normalization as training
        # -----------------------------
        center = np.mean(seq[:,11:13,:], axis=1, keepdims=True)
        seq = seq - center

        seq = np.expand_dims(seq, axis=0)   # (1,30,17,3)

        # -----------------------------
        # Predict
        # -----------------------------
        pred = model.predict(seq, verbose=0)[0][0]

        # -----------------------------
        # SMOOTHING (moving average)
        # -----------------------------
        sequence_preds.append(pred)

        if len(sequence_preds) > 10:
            sequence_preds.pop(0)

        avg_pred = sum(sequence_preds) / len(sequence_preds)

        # -----------------------------
        # THRESHOLD FIX
        # -----------------------------
        if avg_pred > 0.85:
            print(f"🚨 Concealing: {avg_pred:.2f}")
        else:
            print(f"✅ Normal: {avg_pred:.2f}")

        # sliding window
        sequence.pop(0)

cap.release()

print("\n✅ Done")