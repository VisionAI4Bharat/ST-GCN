import os
import numpy as np

def standardize_skeletons(source_dir="./skeleton_data", output_dir="./model_ready_data", target_frames=150):
    """Pads short videos and trims long videos so every array is exactly (150, 33, 3)."""
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for class_folder in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_folder)
        if not os.path.isdir(class_path): continue

        out_class_dir = os.path.join(output_dir, class_folder)
        if not os.path.exists(out_class_dir):
            os.makedirs(out_class_dir)

        for npy_file in os.listdir(class_path):
            if not npy_file.endswith(".npy"): continue

            input_path = os.path.join(class_path, npy_file)
            output_path = os.path.join(out_class_dir, npy_file)

            # 1. Load the raw skeleton data
            skeleton = np.load(input_path)
            current_frames = skeleton.shape[0]

            # 2. Safety check: skip empty arrays (like the corrupted video)
            if current_frames == 0:
                continue

            # 3. Standardization Logic
            if current_frames > target_frames:
                # TRUNCATE: Take the middle 150 frames to ensure we capture the peak action
                start_idx = (current_frames - target_frames) // 2
                standardized_skeleton = skeleton[start_idx : start_idx + target_frames]
            
            elif current_frames < target_frames:
                # PAD: Add empty frames (zeros) to the end of the video
                pad_length = target_frames - current_frames
                # We only pad the 0th dimension (frames), leaving nodes (33) and coordinates (3) alone
                pad_width = ((0, pad_length), (0, 0), (0, 0))
                standardized_skeleton = np.pad(skeleton, pad_width, mode='constant', constant_values=0)
            
            else:
                # Exactly 150 frames already
                standardized_skeleton = skeleton

            # 4. Save the flawless array to the new folder
            np.save(output_path, standardized_skeleton)
            print(f"✅ Processed {npy_file}: {current_frames} -> {standardized_skeleton.shape[0]} frames")

    print("\n🎉 Standardization complete! All data is strictly shaped (150, 33, 3).")

if __name__ == "__main__":
    standardize_skeletons()