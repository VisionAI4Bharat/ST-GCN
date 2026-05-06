# ST-GCN for Action Recognition

A Spatial-Temporal Graph Convolutional Network (ST-GCN) implementation using TensorFlow and Keras for detecting specific actions (Binary Classification: Normal vs. Concealing). This project uses human keypoints extracted via MoveNet to analyze movement patterns over time.

## 🚀 Overview

The pipeline involves extracting 17 keypoints from video frames, normalizing them, calculating bone features (vector differences between joints), and training a temporal-spatial model to classify the behavior.

### Key Features
- **MoveNet Integration**: Uses Google's MoveNet (Lightning) for robust real-time keypoint extraction.
- **Multi-modal Learning**: Supports training on Joint positions, Bone vectors, or a combination of both.
- **ST-GCN Architecture**: Custom Keras implementation of Spatial-Temporal Graph Convolutions.
- **Ensemble Evaluation**: Scripts for combined inference using both Joint and Bone models for improved accuracy.

---

## 📁 Project Structure

```
ST-GCN/
├── model/
│   └── stgcn.py          # Core ST-GCN model architecture
├── config/
│   └── train.yaml        # Training hyperparameters and data config
├── extract_keypoints.py  # Script to extract keypoints from raw videos
├── create_datasets.py    # Prepares separate Joint and Bone datasets
├── create_sequences.py   # Prepares combined (Joint + Bone) dataset
├── train_stgcn.py       # Main training script (Combined features)
├── train_joint.py       # Training script for Joint features only
├── train_bone.py        # Training script for Bone features only
├── test_model.py        # Inference script for the combined model
├── test_ensemble.py     # Inference script using Joint + Bone ensemble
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
Place your videos in a `dataset/` folder with subdirectories for each class:
```
dataset/
├── normal/
└── concealing/
```
Run the extraction script:
```bash
python extract_keypoints.py
```
This generates `.npy` files for each video in a `keypoints/` folder.

### 2. Create Datasets
To create the processed sequences for training:
```bash
python create_datasets.py
# OR
python create_sequences.py
```
This generates `X_joint.npy`, `X_bone.npy`, and `Y.npy` (or `X.npy` for combined).

### 3. Training
Train the model(s) using the provided scripts:
```bash
python train_stgcn.py
# For individual modalities:
python train_joint.py
python train_bone.py
```
Configuration like batch size and epochs can be modified in `config/train.yaml`.

### 4. Inference
Run inference on a test video:
```bash
python test_model.py
# Or use the ensemble for better results:
python test_ensemble.py
```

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

## 🔗 Links to Past Works
- [Skeleton Based Action Recognition](https://github.com/negarhdr/skeleton-based-action-recognition)
- [Awesome Skeleton-based Action Recognition](https://github.com/firework8/Awesome-Skeleton-based-Action-Recognition)
- [MMSkeleton](https://github.com/open-mmlab/mmskeleton/tree/b4c076baa9e02e69b5876c49fa7c509866d902c7)
- [2s-AGCN](https://github.com/lshiwjx/2s-AGCN)
- [OpenDR](https://github.com/opendr-eu/opendr)
