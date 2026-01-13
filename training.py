#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch Video Feature Extractor with Frame Context (Mediapipe + Gaze)
-------------------------------------------------------------------
- Reads annotations.csv (must contain videoFileName, frame or timestamp_sec)
- Scans a directory for matching video files
- Extracts facial, gaze, and distance-based geometric features
- For each annotated frame, also extracts features for previous 5 and next 5 frames
- Saves all features into a single CSV: output_features/all_features.csv
"""

import os
import cv2
import pandas as pd
import numpy as np
import mediapipe as mp
from l2cs import Pipeline
import torch
from datetime import datetime

# -------------------- CONFIG --------------------
VIDEO_DIR = "D:\\python_latest\\lookingOut_live_testScript\\videolabeller\\trained_videos\\"
ANNOTATION_CSV = "annotations.csv"
OUTPUT_DIR = "output_features"
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, f"feature_dataset_{timestamp}.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------- MODELS --------------------
gaze_pipeline = Pipeline(
    weights='./models/L2CSNet_gaze360.pkl',
    arch='ResNet50',
    device=torch.device('cpu')
)

CALIBRATION_FILE = "./models/distance_xy.csv"
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# ---------------------- CALIBRATION ----------------------
distance_df = pd.read_csv(CALIBRATION_FILE)
coeffs = np.polyfit(distance_df["distance_pixel"], distance_df["distance_cm"], 2)

# -------------------- FEATURE EXTRACTION --------------------
def process_frame(frame, frame_number, fps=30):
    """Extracts facial and gaze-based geometric features (no ML prediction)."""
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        x_coords = [lm.x * w for lm in face_landmarks.landmark]
        y_coords = [lm.y * h for lm in face_landmarks.landmark]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        face_width = int(x_max - x_min)
        face_height = int(y_max - y_min)

        # Eye coordinates
        left_eye = face_landmarks.landmark[468]
        right_eye = face_landmarks.landmark[473]
        left_eye_px = (int(left_eye.x * w), int(left_eye.y * h))
        right_eye_px = (int(right_eye.x * w), int(right_eye.y * h))

        # Face center deviation
        mid_x = (left_eye_px[0] + right_eye_px[0]) // 2
        mid_y = (left_eye_px[1] + right_eye_px[1]) // 2
        diff_x = (w // 2) - mid_x
        diff_y = (h // 2) - mid_y

        # Distance estimation
        dist_px = np.linalg.norm(np.array(left_eye_px) - np.array(right_eye_px))
        a, b, c = coeffs
        distance_cm = a * dist_px**2 + b * dist_px + c
        distance_cm_rounded = int(round(distance_cm))

        # Gaze estimation
        gaze_results = gaze_pipeline.step(frame)
        if len(gaze_results.pitch) > 0:
            pitch = float(f"{gaze_results.pitch[0]:.2f}")
            yaw = float(f"{gaze_results.yaw[0]:.2f}")
        else:
            pitch, yaw = 0.0, 0.0
    else:
        mid_x = mid_y = diff_x = diff_y = 0
        pitch = yaw = 0.0
        distance_cm_rounded = face_width = face_height = 0

    return {
        "time": round(frame_number / fps, 2),
        "frame": frame_number,
        "mid_x": mid_x,
        "mid_y": mid_y,
        "diff_x": diff_x,
        "diff_y": diff_y,
        "frame_width": w,
        "frame_height": h,
        "pitch": pitch,
        "yaw": yaw,
        "distance_cm": distance_cm_rounded,
        "face_width": face_width,
        "face_height": face_height
    }

# -------------------- MAIN PROCESSOR --------------------
def process_videos():
    if not os.path.exists(ANNOTATION_CSV):
        print(f"❌ Missing {ANNOTATION_CSV}")
        return

    annotations = pd.read_csv(ANNOTATION_CSV)
    if not any(col in annotations.columns for col in ["videoFileName", "frame", "timestamp_sec"]):
        print("❌ CSV must have videoFileName and frame or timestamp_sec columns")
        return

    all_results = []
    video_files = [f for f in os.listdir(VIDEO_DIR) if f.lower().endswith((".mp4", ".avi", ".mov",".mkv"))]

    if not video_files:
        print("⚠️ No video files found in", VIDEO_DIR)
        return

    for video_name in video_files:
        video_path = os.path.join(VIDEO_DIR, video_name)
        df_filtered = annotations[annotations["videoFileName"] == video_name]

        if df_filtered.empty:
            print(f"⚠️ Skipping {video_name} (no matching rows in CSV)")
            continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open {video_name}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"▶ Processing {video_name} ({total_frames} frames @ {fps:.1f} fps)...")

        for _, row in df_filtered.iterrows():
            # Determine main frame number
            if "frame" in row and not pd.isna(row["frame"]):
                main_frame = int(row["frame"])
            elif "timestamp_sec" in row and not pd.isna(row["timestamp_sec"]):
                main_frame = int(float(row["timestamp_sec"]) * fps)
            else:
                continue

            # Generate frame window: previous 5, current, next 5
            frame_window = range(max(0, main_frame - 5), min(total_frames, main_frame + 6))

            for frame_num in frame_window:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                success, frame = cap.read()
                if not success or frame is None:
                    continue

                features = process_frame(frame, frame_num, fps)
                features["videoFileName"] = video_name
                features["label"] = row.get("label", "")
                all_results.append(features)

        cap.release()

    if all_results:
        df_out = pd.DataFrame(all_results)
        df_out.to_csv(OUTPUT_FILE, index=False)
        print(f"✅ Saved {len(df_out)} total feature rows → {OUTPUT_FILE}")
    else:
        print("⚠️ No frames processed.")

# -------------------- ENTRY --------------------
if __name__ == "__main__":
    process_videos()
