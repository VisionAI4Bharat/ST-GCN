import cv2
import os
import numpy as np
import mediapipe as mp

def extract_skeletons(source_dir="./auto_trimmed_dataset", output_dir="./skeleton_data"):
    """Extracts MediaPipe pose landmarks from videos and saves them as NumPy arrays."""
    
    # 1. Initialize MediaPipe Pose the standard way
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for class_folder in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_folder)
        if not os.path.isdir(class_path): continue

        out_class_dir = os.path.join(output_dir, class_folder)
        if not os.path.exists(out_class_dir):
            os.makedirs(out_class_dir)

        for video_file in os.listdir(class_path):
            if not video_file.endswith(".mp4"): continue
            
            vid_path = os.path.join(class_path, video_file)
            
            # Change the output file extension from .mp4 to .npy
            npy_filename = video_file.replace(".mp4", ".npy")
            output_path = os.path.join(out_class_dir, npy_filename)
            
            # Skip if we already extracted this video
            if os.path.exists(output_path):
                print(f"⏭️ Skipping {video_file} (Already extracted)")
                continue

            print(f"🦴 Extracting skeleton from: {video_file}...")
            
            cap = cv2.VideoCapture(vid_path)
            video_skeletons = []
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                # MediaPipe requires RGB images
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(image_rgb)
                
                # Extract the 33 landmarks (x, y, z coordinates)
                frame_landmarks = []
                if results.pose_landmarks:
                    for landmark in results.pose_landmarks.landmark:
                        frame_landmarks.append([landmark.x, landmark.y, landmark.z])
                else:
                    # If no person is detected, append zeros
                    frame_landmarks = [[0.0, 0.0, 0.0] for _ in range(33)]
                    
                video_skeletons.append(frame_landmarks)

            cap.release()
            
            # Convert to a 3D NumPy array: (Frames, Nodes, Coordinates)
            skeleton_array = np.array(video_skeletons)
            np.save(output_path, skeleton_array)
            print(f"✅ Saved shape {skeleton_array.shape} to {npy_filename}")

    pose.close()
    print("\n🎉 Skeleton extraction complete! Your data is ready for the ST-GCN.")

if __name__ == "__main__":
    extract_skeletons()