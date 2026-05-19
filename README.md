# Retail Action Recognition Dataset Downloader (ST-GCN)

This repository contains an automated data pipeline to build a customized video dataset for training activity detection models, specifically Spatio-Temporal Graph Convolutional Networks (ST-GCN), in retail environments.

Due to GitHub's file size limitations, the raw `.mp4` CCTV video files are **not** hosted in this repository. Instead, we provide the scripts and configuration files required to generate the exact dataset locally.

## 🛠️ Prerequisites

To run the downloader, you will need Python installed on your system along with the `yt-dlp` library.

Install the required library using pip:
```bash
pip install yt-dlp
```

## 📂 Repository Contents

* `dataset_download.py`: The main Python execution script that handles the downloading and file organization.
* `config.json`: The configuration file containing the target action classes and the number of videos to download per class.
* `README.md`: Project documentation.

## 🚀 How to Generate the Dataset

1.  Clone this repository to your local machine.
2.  Open your terminal and navigate to the repository folder.
3.  Execute the downloader script:
    ```bash
    python dataset.py
    ```

The script will read the `config.json` file, scour YouTube for the top search results for each class, and automatically download the videos.

## 📊 Dataset Structure & Categories

By default, the script is configured to download 10 videos for each of the following 7 action categories:

1.  Smash and grab retail theft
2.  Shoplifter running away from store
3.  Thief filling bag with stolen goods
4.  Customer falling down in store
5.  Physical altercation in retail store
6.  Customer walking and pushing shopping cart
7.  Customer reaching high top shelf

Once the script completes, it will generate a `retail_stgcn_dataset` directory organized by class name to easily feed into your preprocessing pipeline (e.g., pose extraction via MediaPipe/OpenPose):

```text
retail_stgcn_dataset/
├── smash_and_grab_retail_theft_cctv/
│   ├── [video_id_1].mp4
│   └── [video_id_2].mp4
├── shoplifter_running_away_from_store_cctv/
├── ...
└── download_archive.txt
```

*Note: The script automatically generates a `download_archive.txt` file. This ensures that if you increase the video count in `config.json` and rerun the script, it will not download duplicate videos.*
