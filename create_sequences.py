import numpy as np
import os

SEQUENCE_LENGTH = 30
DATA_PATH = "keypoints"

X, Y = [], []

label_map = {
    "normal": 0,
    "concealing": 1
}

def normalize(seq):
    center = np.mean(seq[:,11:13,:], axis=1, keepdims=True)
    return seq - center

for file in os.listdir(DATA_PATH):
    if not file.endswith(".npy"):
        continue

    data = np.load(os.path.join(DATA_PATH, file))

    if len(data) < SEQUENCE_LENGTH:
        continue

    label = label_map[file.split("_")[0]]

    for i in range(len(data) - SEQUENCE_LENGTH):
        seq = data[i:i+SEQUENCE_LENGTH]
        seq = normalize(seq)

        X.append(seq)
        Y.append(label)

X = np.array(X)
Y = np.array(Y)

print("X shape:", X.shape)  # (samples, 30, 17, 3)

np.save("X.npy", X)
np.save("Y.npy", Y)

print("Dataset ready!")