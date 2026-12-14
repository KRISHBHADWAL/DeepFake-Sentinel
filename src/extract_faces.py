"""
extract_faces.py
----------------
Face extraction preprocessing pipeline for DeepFake Sentinel.

Reads raw video files, detects faces with MTCNN, and saves cropped face
images for training.

Run from the src/ directory:
    conda activate deepfake
    cd src
    python extract_faces.py

=== CONFIGURATION ===
Update the paths and parameters in the config section below
when switching to a new or larger dataset.
"""

import os
import cv2
import glob
from tqdm import tqdm
from facenet_pytorch import MTCNN
import torch
import warnings
from PIL import Image

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════
# ▼▼▼  CONFIGURATION — UPDATE WHEN CHANGING DATASETS  ▼▼▼
# ══════════════════════════════════════════════════════════════════

# --- Dataset Paths ---
# Root directory that contains your video dataset
# Using relative paths from src/ — points to the DFDC dataset in the project folder
DATASET_ROOT = os.path.join(
    "..", "dataset", "DFDC_Dataset"
)

# Subdirectories containing Fake and Real videos
# ★ CHANGE THESE when pointing to a different dataset ★
FAKE_VIDEOS_DIR = os.path.join(DATASET_ROOT, "Fake")
REAL_VIDEOS_DIR = os.path.join(DATASET_ROOT, "Real")

# Output directory for extracted face crops
PROCESSED_DATA_DIR = os.path.join("..", "processed_data", "train")

# --- Extraction Parameters ---
FRAMES_PER_VIDEO = 15             # ← Number of face crops to extract per video
                                   #    Increase to 25-40 for larger/richer datasets
FACE_IMAGE_SIZE  = 300             # ← Must match IMAGE_SIZE in train.py (300 for tf_efficientnetv2_s)
FACE_MARGIN      = 20             # ← Pixel margin around detected face
KEEP_ALL_FACES   = True           # ← True: extract ALL faces per frame
                                   #    False: only most prominent face
VIDEO_EXTENSIONS = ('*.mp4', '*.avi', '*.mov', '*.mkv', '*.webm')

# ══════════════════════════════════════════════════════════════════
# ▲▲▲  END CONFIGURATION  ▲▲▲
# ══════════════════════════════════════════════════════════════════


# 1. Configure the device (GPU vs CPU)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Running face extraction on device: {device}')

# 2. Initialize the MTCNN model from facenet-pytorch
mtcnn = MTCNN(
    image_size=FACE_IMAGE_SIZE,
    margin=FACE_MARGIN,
    keep_all=KEEP_ALL_FACES,
    post_process=False,
    device=device
)

def extract_faces(video_path, output_dir, label, num_frames=FRAMES_PER_VIDEO):
    """
    Extract faces from a single video and save them as images.
    
    Args:
        video_path (str): Path to the input video file.
        output_dir (str): Base directory for processed images.
        label (str): 'real' or 'fake'.
        num_frames (int): Number of frames to sample per video.
    """
    # Create the output directory if it doesn't exist
    target_dir = os.path.join(output_dir, label)
    os.makedirs(target_dir, exist_ok=True)
    
    # Video identifier (exclude extension) to name frames uniquely
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Initialize OpenCV VideoCapture
    v_cap = cv2.VideoCapture(video_path)
    if not v_cap.isOpened():
        print(f"Error opening video stream or file: {video_path}")
        return 0

    # Determine frame sampling rate
    v_len = int(v_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if v_len == 0:
        v_cap.release()
        return 0
    
    # We want to extract exactly 'num_frames' frames uniformly spaced across the video
    sample_interval = max(1, v_len // num_frames)
    
    frames_extracted = 0
    faces_saved = 0
    frame_idx = 0
    
    while v_cap.isOpened() and frames_extracted < num_frames:
        success, raw_frame = v_cap.read()
        if not success:
            break
            
        if frame_idx % sample_interval == 0:
            # OpenCV loads images in BGR format, but MTCNN expects RGB (PIL Image)
            frame_rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)
            
            if KEEP_ALL_FACES:
                # Detect all faces and save each one
                boxes, probs = mtcnn.detect(pil_frame)
                if boxes is not None:
                    for fi, (box, conf) in enumerate(zip(boxes, probs)):
                        if conf is None or conf < 0.85:
                            continue
                        x1, y1, x2, y2 = [int(b) for b in box]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2 = min(frame_rgb.shape[1], x2)
                        y2 = min(frame_rgb.shape[0], y2)
                        
                        if (x2 - x1) < 20 or (y2 - y1) < 20:
                            continue
                        
                        face_crop = frame_rgb[y1:y2, x1:x2]
                        face_pil = Image.fromarray(face_crop).resize((FACE_IMAGE_SIZE, FACE_IMAGE_SIZE))
                        save_path = os.path.join(target_dir, f"{video_name}_f{frame_idx}_face{fi}.jpg")
                        face_pil.save(save_path, quality=95)
                        faces_saved += 1
            else:
                # Original behavior: save single most prominent face
                face_save_path = os.path.join(target_dir, f"{video_name}_frame_{frame_idx}.jpg")
                try:
                    mtcnn(pil_frame, save_path=face_save_path)
                    faces_saved += 1
                except Exception:
                    pass
                
            frames_extracted += 1
            
        frame_idx += 1
        
    v_cap.release()
    return faces_saved

def find_videos(directory):
    """Find all video files in a directory."""
    videos = []
    for ext in VIDEO_EXTENSIONS:
        videos.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(videos)

if __name__ == '__main__':
    print("=" * 60)
    print("  DEEPFAKE SENTINEL — Face Extraction Pipeline")
    print("=" * 60)
    print(f"  Fake videos dir: {FAKE_VIDEOS_DIR}")
    print(f"  Real videos dir: {REAL_VIDEOS_DIR}")
    print(f"  Output dir:      {os.path.abspath(PROCESSED_DATA_DIR)}")
    print(f"  Frames/video:    {FRAMES_PER_VIDEO}")
    print(f"  Face size:       {FACE_IMAGE_SIZE}x{FACE_IMAGE_SIZE}")
    print(f"  Keep all faces:  {KEEP_ALL_FACES}")
    print("=" * 60)
    
    # Check if the raw data folders exist before proceeding
    if not os.path.exists(FAKE_VIDEOS_DIR) or not os.path.exists(REAL_VIDEOS_DIR):
        print("\nERROR: The dataset directories do not exist as configured.")
        print(f"  Checked Fake dir: {FAKE_VIDEOS_DIR}")
        print(f"  Checked Real dir: {REAL_VIDEOS_DIR}")
        print("\n★ UPDATE the FAKE_VIDEOS_DIR and REAL_VIDEOS_DIR paths at the top of this file. ★")
    else:
        fake_videos = find_videos(FAKE_VIDEOS_DIR)
        real_videos = find_videos(REAL_VIDEOS_DIR)

        print(f"\nFound {len(fake_videos)} Fake videos and {len(real_videos)} Real videos.\n")

        total_fake_faces = 0
        print("Extracting faces from FAKE videos...")
        for vp in tqdm(fake_videos, desc="Fake"):
            total_fake_faces += extract_faces(vp, PROCESSED_DATA_DIR, "fake")
            
        total_real_faces = 0
        print("\nExtracting faces from REAL videos...")
        for vp in tqdm(real_videos, desc="Real"):
            total_real_faces += extract_faces(vp, PROCESSED_DATA_DIR, "real")
            
        print("\n" + "=" * 60)
        print(f"Face extraction complete!")
        print(f"  Fake faces saved: {total_fake_faces}")
        print(f"  Real faces saved: {total_real_faces}")
        print(f"  Output directory:  {os.path.abspath(PROCESSED_DATA_DIR)}")
        print("=" * 60)
        print("\nNext step: Run  python train.py  to train the model.")
