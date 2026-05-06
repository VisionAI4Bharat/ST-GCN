# ST-GCN for Action Recognition

A Spatial-Temporal Graph Convolutional Network (ST-GCN) implementation using TensorFlow and Keras for detecting specific actions (Binary Classification: Normal vs. Concealing). This project uses human keypoints extracted via MoveNet to analyze movement patterns over time.

## 🚀 Overview

The pipeline involves extracting 17 keypoints from video frames, normalizing them, calculating bone features (vector differences between joints), and training a temporal-spatial model to classify the behavior.

---

## 🦴 Keypoints & MoveNet

This project utilizes **Google MoveNet (Lightning)** for high-speed, high-accuracy pose estimation. 

### Keypoint Structure
MoveNet extracts 17 body keypoints per frame. Each keypoint is represented as a vector of shape `(3,)`: `[y, x, confidence_score]`. The full frame representation is a matrix of shape `(17, 3)`.

**Detected Joints:**
- Nose, Left/Right Eye, Left/Right Ear
- Left/Right Shoulder, Left/Right Elbow, Left/Right Wrist
- Left/Right Hip, Left/Right Knee, Left/Right Ankles

---

## 📁 Project Structure

```
ST-GCN/
├── model/
│   └── stgcn.py          # Core ST-GCN model architecture
├── config/
│   └── train.yaml        # Training hyperparameters and data config
├── extract_keypoints.py  # Uses MoveNet to process raw videos and save keypoints as .npy files
├── create_datasets.py    # Processes raw keypoints into separate Joint and Bone datasets (X_joint.npy, X_bone.npy)
├── create_sequences.py   # Processes raw keypoints into a combined Joint+Bone dataset (X.npy)
├── train_stgcn.py       # Main script for training the ST-GCN on the combined (Joint + Bone) dataset
├── train_joint.py       # Specialized script for training only on Joint positions
├── train_bone.py        # Specialized script for training only on Bone vectors
├── test_model.py        # Inference script using a single (usually combined) model
├── test_ensemble.py     # Inference script using Late Fusion (averaging Joint + Bone model predictions)
└── stgcn_model/          # Saved model directory (TensorFlow SavedModel format)
```

---

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd ST-GCN
   ```

2. Install dependencies:
   ```bash
   pip install tensorflow tensorflow-hub opencv-python numpy pyyaml scikit-learn
   ```

---

## 🏃 Workflow

### 1. Data Preparation
Place your videos in a `dataset/` folder with subdirectories for each class (`normal/`, `concealing/`).
Run the extraction script:
```bash
python extract_keypoints.py
```
This uses MoveNet to generate `.npy` files for each video in a `keypoints/` folder.

### 2. Create Datasets
To create the processed sequences for training:
- **`python create_datasets.py`**: Prepares separate modalities (Joint vs. Bone) for ensemble training.
- **`python create_sequences.py`**: Prepares a combined 6-channel feature set for the standard ST-GCN.

### 3. Training
Train the model(s) using the provided scripts:
```bash
python train_stgcn.py       # Combined features
# For individual modalities:
python train_joint.py       # Joint only
python train_bone.py        # Bone only
```

### 4. Inference
- **`python test_model.py`**: Runs inference using the single combined model.
- **`python test_ensemble.py`**: Uses an ensemble approach by loading both Joint and Bone models and averaging their prediction probabilities for better robustness.

---

## 🧠 Model Details

- **Input Shape**: `(sequence_length, 17, channels)`
  - `sequence_length`: Default is 30 frames.
  - `17`: Number of MoveNet keypoints.
  - `channels`: 3 (x, y, confidence) or 6 (Joint + Bone features).
- **Normalization**: Keypoints are normalized by centering them around the midpoint of the hips (joints 11 and 12).
- **Architecture**:
  - Spatial processing via Dense layers (acting as learnable adjacency weighting).
  - Temporal processing via 2D Convolutions across the time dimension.
  - Global Average Pooling followed by a Sigmoid classifier.

---

## ⚙️ Configuration

The `config/train.yaml` file allows you to tune:
- `batch_size`: Number of sequences per training step.
- `epochs`: Number of full passes over the dataset.
- `learning_rate`: Step size for the Adam optimizer.
- `sequence_length`: Number of frames per window.

---

## 🚀 Future Work
1. **Model Metrics**: Add detailed training and validation metrics including Precision, Recall, F1-Score, and AUC to monitor performance more effectively.

---

## 🔗 Links to Past Works
- [Skeleton Based Action Recognition](https://github.com/negarhdr/skeleton-based-action-recognition)
- [Awesome Skeleton-based Action Recognition](https://github.com/firework8/Awesome-Skeleton-based-Action-Recognition)
- [MMSkeleton](https://github.com/open-mmlab/mmskeleton/tree/b4c076baa9e02e69b5876c49fa7c509866d902c7)
- [2s-AGCN](https://github.com/lshiwjx/2s-AGCN)
- [OpenDR](https://github.com/opendr-eu/opendr)
