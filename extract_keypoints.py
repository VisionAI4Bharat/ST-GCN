import tensorflow as tf
import tensorflow_hub as hub
import cv2
import numpy as np
import os

# Load MoveNet
model = hub.load("https://tfhub.dev/google/movenet/singlepose/lightning/4")
movenet = model.signatures['serving_default']

def preprocess(frame):
    img = cv2.resize(frame, (192, 192))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.expand_dims(img, axis=0)
    return tf.convert_to_tensor(img, dtype=tf.int32)

def get_keypoints(frame):
    outputs = movenet(input=preprocess(frame))
    return outputs['output_0'].numpy()[0][0]   # (17,3)

DATASET_PATH = "dataset"
OUTPUT_PATH = "keypoints"

os.makedirs(OUTPUT_PATH, exist_ok=True)

label_map = ["normal", "concealing"]

for label in label_map:
    folder = os.path.join(DATASET_PATH, label)

    for video in os.listdir(folder):
        video_path = os.path.join(folder, video)
        cap = cv2.VideoCapture(video_path)

        all_kp = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            kp = get_keypoints(frame)
            all_kp.append(kp)

        cap.release()

        save_name = f"{label}_{video.split('.')[0]}.npy"
        np.save(os.path.join(OUTPUT_PATH, save_name), np.array(all_kp))

        print("Saved:", save_name)