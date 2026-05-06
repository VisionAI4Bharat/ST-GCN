# ================================
# create_datasets.py
# Creates:
# X_joint.npy
# X_bone.npy
# Y.npy
# ================================

import numpy as np
import os

SEQUENCE_LENGTH = 30
DATA_PATH = "keypoints"

X_joint = []
X_bone = []
Y = []

label_map = {
    "normal": 0,
    "concealing": 1
}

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
# Normalize skeleton
# -----------------------------
def normalize(seq):
    center = np.mean(seq[:,11:13,:], axis=1, keepdims=True)
    return seq - center

# -----------------------------
# Bone feature extraction
# -----------------------------
def get_bones(seq):
    T = seq.shape[0]

    bones = np.zeros((T, 17, 3))

    for i, j in BONES:
        bones[:, j, :] = seq[:, j, :] - seq[:, i, :]

    return bones

# -----------------------------
# Process all files
# -----------------------------
for file in os.listdir(DATA_PATH):

    if not file.endswith(".npy"):
        continue

    filepath = os.path.join(DATA_PATH, file)
    data = np.load(filepath)

    if len(data) < SEQUENCE_LENGTH:
        continue

    label_name = file.split("_")[0]
    label = label_map[label_name]

    # reshape to (frames,17,3)
    data = data.reshape(-1,17,3)

    for i in range(len(data) - SEQUENCE_LENGTH):

        seq = data[i:i+SEQUENCE_LENGTH]

        seq = normalize(seq)

        bone = get_bones(seq)

        X_joint.append(seq)
        X_bone.append(bone)
        Y.append(label)

X_joint = np.array(X_joint)
X_bone = np.array(X_bone)
Y = np.array(Y)

print("Joint shape:", X_joint.shape)
print("Bone shape:", X_bone.shape)
print("Labels shape:", Y.shape)

np.save("X_joint.npy", X_joint)
np.save("X_bone.npy", X_bone)
np.save("Y.npy", Y)

print("\nDatasets saved!")