import tensorflow as tf
import tensorflow_hub as hub
import cv2
import numpy as np

model = tf.keras.models.load_model("stgcn_model")

movenet_model = hub.load("https://tfhub.dev/google/movenet/singlepose/lightning/4")
movenet = movenet_model.signatures['serving_default']

def preprocess(frame):
    img = cv2.resize(frame, (192,192))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0)
    return tf.convert_to_tensor(img, dtype=tf.int32)

def get_keypoints(frame):
    outputs = movenet(input=preprocess(frame))
    return outputs['output_0'].numpy()[0][0]

# SAME bone logic
BONES = [
    (0,1),(0,2),(1,3),(2,4),(0,5),(0,6),
    (5,7),(7,9),(6,8),(8,10),(5,6),
    (5,11),(6,12),(11,12),(11,13),(13,15),
    (12,14),(14,16)
]

def get_bones(seq):
    T = seq.shape[0]

    # create same shape as joints
    bones = np.zeros((T, 17, 3))

    for i, j in BONES:
        bones[:, j, :] = seq[:, j, :] - seq[:, i, :]

    return bones

cap = cv2.VideoCapture("Walking While Using Phone .mp4")

sequence = []
sequence_preds = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    kp = get_keypoints(frame)
    sequence.append(kp)

    if len(sequence) == 30:
        seq = np.array(sequence)

        center = np.mean(seq[:,11:13,:], axis=1, keepdims=True)
        seq = seq - center

        bone = get_bones(seq)
        combined = np.concatenate([seq, bone], axis=-1)

        combined = np.expand_dims(combined, axis=0)

        pred = model.predict(combined, verbose=0)[0][0]

        sequence_preds.append(pred)
        if len(sequence_preds) > 10:
            sequence_preds.pop(0)

        avg_pred = sum(sequence_preds) / len(sequence_preds)

        if avg_pred > 0.92:
            print(f"🚨 Concealing: {avg_pred:.2f}")
        elif avg_pred < 0.70:
            print(f"✅ Normal: {avg_pred:.2f}")
        else:
            print(f"⚠️ Uncertain: {avg_pred:.2f}")

        sequence.pop(0)

cap.release()