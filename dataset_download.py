import json
import os
import yt_dlp

def download_videos_from_json(json_filepath="config.json"):
    # 1. Load the JSON configuration
    with open(json_filepath, 'r') as file:
        config = json.load(file)

    base_dir = config.get("download_directory", "./dataset")
    categories = config.get("categories", [])

    # 2. Ensure the base directory exists
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)

    # This archive file keeps track of downloaded video IDs so they aren't downloaded again
    archive_file = os.path.join(base_dir, "download_archive.txt")

    # 3. Iterate through each category in the JSON
    for category in categories:
        query = category["query"]
        count = category["count"]
        
        print(f"\n[{query}] - Searching and downloading top {count} videos...")
        
        # Create a subfolder for each specific class/action 
        # (Helpful for formatting data for your ST-GCN model later)
        class_folder_name = query.replace(" ", "_")
        class_dir = os.path.join(base_dir, class_folder_name)
        
        if not os.path.exists(class_dir):
            os.makedirs(class_dir)

        # 4. Configure yt-dlp options
        ydl_opts = {
            # Save format: base_dir/class_name/video_id.ext
            'outtmpl': os.path.join(class_dir, '%(id)s.%(ext)s'),
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best', # Prefer mp4
            'download_archive': archive_file, # Prevents duplicates on future runs
            'ignoreerrors': True, # Skip unavailable videos without stopping the script
            'quiet': False,
            'no_warnings': True,
        }

        # 5. Execute the search and download
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # yt-dlp syntax for searching: "ytsearch[count]:[query]"
            search_string = f"ytsearch{count}:{query}"
            ydl.download([search_string])

    print("\nDataset download process completed!")

if __name__ == "__main__":
    download_videos_from_json("config.json")