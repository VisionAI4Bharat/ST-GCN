import tensorflow as tf
import tensorflow_hub as hub
import cv2
import numpy as np

# -----------------------------
# Load models
# -----------------------------
joint_model = tf.keras.models.load_model("joint_model")
bone_model = tf.keras.models.load_model("bone_model")

# -----------------------------
# Load MoveNet
# -----------------------------
movenet_model = hub.load(
    "https://tfhub.dev/google/movenet/singlepose/lightning/4"
)

movenet = movenet_model.signatures['serving_default']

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

    kp = outputs['output_0'].numpy()[0][0]

    return kp

# -----------------------------
# Bone features
# -----------------------------
def get_bones(seq):

    T = seq.shape[0]

    bones = np.zeros((T,17,3))

    for i, j in BONES:
        bones[:, j, :] = seq[:, j, :] - seq[:, i, :]

    return bones

# -----------------------------
# Video
# -----------------------------
cap = cv2.VideoCapture("Walking While Using Phone .mp4")

if not cap.isOpened():
    print("Video not found")
    exit()

sequence = []

print("\n🚀 Starting prediction...\n")

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    kp = get_keypoints(frame)

    sequence.append(kp)

    if len(sequence) == 30:

        seq = np.array(sequence)

        # normalize
        center = np.mean(seq[:,11:13,:], axis=1, keepdims=True)

        seq = seq - center

        # create bone
        bone = get_bones(seq)

        # batch dimension
        joint_input = np.expand_dims(seq, axis=0)
        bone_input = np.expand_dims(bone, axis=0)

        # predictions
        joint_pred = joint_model.predict(
            joint_input,
            verbose=0
        )[0][0]

        bone_pred = bone_model.predict(
            bone_input,
            verbose=0
        )[0][0]

        # ensemble
        final_pred = (joint_pred + bone_pred) / 2

        # decision
        if final_pred > 0.93:
            print(f"🚨 Concealing: {final_pred:.2f}")

        elif final_pred < 0.65:
            print(f"✅ Normal: {final_pred:.2f}")

        else:
            print(f"⚠️ Uncertain: {final_pred:.2f}")

        sequence.pop(0)

cap.release()

print("\n✅ Done")