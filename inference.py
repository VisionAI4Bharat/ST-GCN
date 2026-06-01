import sys
import os
import cv2
import numpy as np
import mediapipe as mp
import torch

# Import your custom AI brain and skeletal structure
from model import ActionClassifier_STGCN
from graph import SkeletonGraph

# These must match the exact alphabetical order from your dataset.py output
CLASSES = [
    'customer_falling_down_in_store_cctv',
    'customer_reaching_high_top_shelf_cctv',
    'customer_walking_and_pushing_shopping_cart_cctv',
    'physical_altercation_in_retail_store_cctv',
    'shoplifter_running_away_from_store_cctv'
]

def extract_and_format_video(video_path, target_frames=150):
    """Runs MediaPipe and instantly pads the data for the model."""
    print(f"🦴 Scanning video: {video_path}...")
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    
    cap = cv2.VideoCapture(video_path)
    video_skeletons = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        
        frame_landmarks = []
        if results.pose_landmarks:
            for landmark in results.pose_landmarks.landmark:
                frame_landmarks.append([landmark.x, landmark.y, landmark.z])
        else:
            frame_landmarks = [[0.0, 0.0, 0.0] for _ in range(33)]
            
        video_skeletons.append(frame_landmarks)
    cap.release()
    pose.close()

    # 1. Convert to NumPy
    skeleton = np.array(video_skeletons)
    current_frames = skeleton.shape[0]
    
    if current_frames == 0:
        print("❌ Error: Could not extract any frames from this video.")
        sys.exit()

    # 2. Pad or Truncate to exactly 150 frames
    if current_frames > target_frames:
        start_idx = (current_frames - target_frames) // 2
        skeleton = skeleton[start_idx : start_idx + target_frames]
    elif current_frames < target_frames:
        pad_length = target_frames - current_frames
        pad_width = ((0, pad_length), (0, 0), (0, 0))
        skeleton = np.pad(skeleton, pad_width, mode='constant', constant_values=0)

    # 3. Convert to PyTorch Tensor and fix dimensions
    data_tensor = torch.tensor(skeleton, dtype=torch.float32)
    # Reshape: (Frames, Nodes, Channels) -> (Channels, Frames, Nodes)
    data_tensor = data_tensor.permute(2, 0, 1)
    
    # Add a "Batch" dimension of 1, because the model expects (Batch, C, T, V)
    data_tensor = data_tensor.unsqueeze(0) 
    
    return data_tensor

def predict_action(video_path):
    # 1. Set up hardware
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 2. Load the blank model and graph
    model = ActionClassifier_STGCN(num_classes=5).to(device)
    graph = SkeletonGraph()
    A = graph.A.to(device)
    
    # 3. Inject your trained "brain" into the model
    if not os.path.exists("stgcn_best_weights.pth"):
        print("❌ Error: 'stgcn_best_weights.pth' not found! Did you run train.py?")
        sys.exit()
        
    model.load_state_dict(torch.load("stgcn_best_weights.pth", map_location=device, weights_only=True))
    model.eval() # Lock the model into "testing" mode (no more learning)

    # 4. Process the raw video
    input_tensor = extract_and_format_video(video_path).to(device)

    # 5. Make the prediction
    print("🧠 Analyzing motion patterns...")
    with torch.no_grad(): # Disable gradient calculation for faster inference
        output = model(input_tensor, A)
        
        # Calculate percentages using Softmax
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
    
    predicted_class = CLASSES[predicted_idx.item()]
    confidence_score = confidence.item() * 100

    # 6. Print the final result
    print("\n" + "="*50)
    print("🎯 ST-GCN PREDICTION RESULTS")
    print("="*50)
    print(f"Action Detected : {predicted_class.upper().replace('_CCTV', '').replace('_', ' ')}")
    print(f"AI Confidence   : {confidence_score:.2f}%")
    print("="*50 + "\n")

if __name__ == "__main__":
    # Check if the user provided a video file in the command line
    if len(sys.argv) < 2:
        print("⚠️ Usage: python inference.py <path_to_video.mp4>")
    else:
        video_file = sys.argv[1]
        predict_action(video_file)