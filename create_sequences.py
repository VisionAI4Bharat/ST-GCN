import numpy as np
import os

SEQUENCE_LENGTH = 30
DATA_PATH = "keypoints"

X, Y = [], []

label_map = {
    "normal": 0,
    "concealing": 1
}

# -----------------------------
# Normalize
# -----------------------------
def normalize(seq):
    center = np.mean(seq[:,11:13,:], axis=1, keepdims=True)
    return seq - center

# -----------------------------
# Bone connections
# -----------------------------
BONES = [
    (0,1),(0,2),
    (1,3),(2,4),
    (0,5),(0,6),
    (5,7),(7,9),
    (6,8),(8,10),
    (5,6),
    (5,11),(6,12),
    (11,12),
    (11,13),(13,15),
    (12,14),(14,16)
]

# -----------------------------
# Create bone features
# -----------------------------
def get_bones(seq):
    T = seq.shape[0]

    # create empty bone array same size as joints
    bones = np.zeros((T, 17, 3))

    for i, j in BONES:
        bones[:, j, :] = seq[:, j, :] - seq[:, i, :]

    return bones
# -----------------------------
# Create sequences
# -----------------------------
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

        bone = get_bones(seq)

        combined = np.concatenate([seq, bone], axis=-1)  # (30,17,6)

        X.append(combined)
        Y.append(label)

X = np.array(X)
Y = np.array(Y)

print("X shape:", X.shape)

np.save("X.npy", X)
np.save("Y.npy", Y)

print("Dataset ready!")