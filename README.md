# 🛒 Retail Action Recognition using ST-GCN

**VisionAI4Bharat - Internship Project**

An end-to-end Machine Learning pipeline for real-time action recognition in retail environments. This project leverages Spatio-Temporal Graph Convolutional Networks (ST-GCN) and 3D human pose estimation to detect specific customer behaviors and security anomalies from CCTV footage.

## 🎯 Supported Action Classes
The model is trained to classify 5 distinct retail actions:
1. `customer_falling_down_in_store`
2. `customer_reaching_high_top_shelf`
3. `customer_walking_and_pushing_shopping_cart`
4. `physical_altercation_in_retail_store`
5. `shoplifter_running_away_from_store`

## 🧠 System Architecture & Pipeline

This codebase is modularized into a complete data science and computer vision pipeline, transforming raw pixels into actionable AI predictions:

### 1. Data Preprocessing & Skeletal Extraction
- **`auto_motion_trimmer.py`**: Scans raw CCTV footage and automatically isolates 6-second clips of peak movement, saving hours of manual editing.
- **`extract_skeletons.py`**: Utilizes **Google MediaPipe** to extract 33 spatial 3D keypoints (X, Y, Z coordinates) for every frame, converting heavy video files into lightweight mathematical data.
- **`pad_skeletons.py`**: Standardizes all temporal data to exactly 150 frames, resulting in uniform `(150, 33, 3)` NumPy arrays ready for the neural network.

### 2. Graph Construction
- **`graph.py`**: Defines the human anatomical structure (Adjacency Matrix) to teach the neural network the physical laws of motion and joint connections (e.g., wrists connect to elbows, not ankles).

### 3. Model Architecture
- **`model.py`**: Custom PyTorch implementation of a **Spatio-Temporal Graph Convolutional Network (ST-GCN)**. It utilizes specialized layers to learn both the spatial layout of the pose and the temporal evolution of the motion across frames.

### 4. Data Augmentation & Training
- **`augment_data.py`**: Implements **Gaussian Noise Injection** to artificially augment the skeletal coordinates. This simulates variations in camera angles and body proportions, effectively doubling the dataset to combat data starvation.
- **`dataset.py`**: Custom PyTorch DataLoader mapping the extracted `.npy` arrays to specific categorical indices.
- **`train.py`**: The main training loop. It features a perfectly balanced **Stratified Split** (80% Train / 20% Val) to prevent class imbalance, and continuously tracks validation metrics to save the optimal `stgcn_best_weights.pth` file while preventing overfitting.

### 5. Production Inference
- **`inference.py`**: An automated, user-facing script that takes a raw, unseen `.mp4` file, runs background skeletal extraction and standardization, feeds the resulting tensor into the trained weights, and outputs a highly readable classification and confidence score.

## 🚀 How to Run

### 1. Setup the Environment
It is highly recommended to use an isolated Conda environment to avoid dependency conflicts (specifically for MediaPipe and PyTorch).
```bash
conda create -n stgcn_env python=3.10
conda activate stgcn_env
pip install torch torchvision torchaudio mediapipe opencv-python numpy
```
2. Train the Model
Ensure your data is extracted and placed in the model_ready_data/ directory. Run the training loop:
```bash
python train.py
(The script will output stgcn_best_weights.pth upon completion).
```

3. Run Inference
To test the model on a brand new video file:

```bash
python inference.py "path/to/test_video.mp4"
Developed as part of the VisionAI4Bharat initiative.
```

```bash
If you add this to the repository, it will automatically format into a beautiful landing page with
```
