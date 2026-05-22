import cv2
import os
import numpy as np
from moviepy import VideoFileClip  # Updated import for v2

def calculate_motion_scores(video_path):
    """Scans the video and returns an array of motion scores per frame."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # We use a Background Subtractor to isolate moving objects from the static store
    backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)
    
    motion_scores = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Resize to process faster
        small_frame = cv2.resize(frame, (640, 360))
        
        # Get the foreground mask (moving pixels become white, static become black)
        fgMask = backSub.apply(small_frame)
        
        # Calculate how much movement happened in this frame
        score = np.sum(fgMask)
        motion_scores.append(score)

    cap.release()
    return motion_scores, fps

def auto_trim_dataset(source_dir="./retail_stgcn_dataset", output_dir="./auto_trimmed_dataset", clip_length_seconds=6):
    """Finds the most active window in each video and trims it."""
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
            output_path = os.path.join(out_class_dir, video_file)
            
            # Skip if already processed
            if os.path.exists(output_path): continue

            print(f"\n🔍 Analyzing movement in: {video_file}...")
            
            # 1. Get motion scores for the whole video
            scores, fps = calculate_motion_scores(vid_path)
            
            if len(scores) == 0:
                print(f"⚠️ Could not read {video_file}")
                continue

            # 2. Find the sliding window with the most total motion
            window_size_frames = int(clip_length_seconds * fps)
            max_score = -1
            best_start_frame = 0
            
            # Slide a window across the video to find the peak activity
            for i in range(len(scores) - window_size_frames):
                window_score = sum(scores[i : i + window_size_frames])
                if window_score > max_score:
                    max_score = window_score
                    best_start_frame = i
                    
            # 3. Calculate timestamps
            start_time = max(0, (best_start_frame / fps) - 1.0) # Add a 1-second buffer before the action
            end_time = start_time + clip_length_seconds
            
            print(f"✂️ Peak action found! Trimming from {start_time:.1f}s to {end_time:.1f}s")
            
            # 4. Trim using MoviePy
            try:
                with VideoFileClip(vid_path) as video:
                    # Make sure we don't try to cut past the end of the video
                    actual_end = min(end_time, video.duration)
                    
                    # NOTE: Changed to subclipped() for MoviePy Version 2
                    trimmed_video = video.subclipped(start_time, actual_end)
                    
                    trimmed_video.write_videofile(
                        output_path, 
                        codec="libx264", 
                        audio=False, 
                        logger=None
                    )
            except Exception as e:
                print(f"❌ Failed to trim {video_file}: {e}")

    print("\n🎉 Automated trimming complete!")

if __name__ == "__main__":
    auto_trim_dataset()