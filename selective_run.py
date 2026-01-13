#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Flask Service for Selective Video Frame/Time Processing
-------------------------------------------------------
"""

import os
import cv2
import numpy as np
import pandas as pd
import logging
import warnings
import joblib
import torch
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
from l2cs import Pipeline
import mediapipe as mp
import shutil

# ---------------------- CONFIG ----------------------
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

CALIBRATION_FILE = "./models/distance_xy.csv"
MODEL_PATH = "E:\\quadrant\\quadrantPipeline\\quadrantPipeline\\decision_tree_model_2025-11-16_18-40-47.pkl"

# ---------------------- SETUP ----------------------
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf.symbol_database")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ---------------------- LOAD MODELS ----------------------
logging.info("Loading ML models...")
clf = joblib.load(MODEL_PATH)

gaze_pipeline = Pipeline(
    weights='./models/L2CSNet_gaze360.pkl',
    arch='ResNet50',
    device=torch.device('cpu')
)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# ---------------------- CALIBRATION ----------------------
distance_df = pd.read_csv(CALIBRATION_FILE)
coeffs = np.polyfit(distance_df["distance_pixel"], distance_df["distance_cm"], 2)

# ---------------------- FLASK APP ----------------------
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER


@app.route("/")
def index():
    return render_template("index.html")


# ----------------------------------------------------------
# Feature Extraction for a Single Frame
# ----------------------------------------------------------
def process_frame(frame, frame_number, fps=30):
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

        left_eye = face_landmarks.landmark[468]
        right_eye = face_landmarks.landmark[473]
        left_eye_px = (int(left_eye.x * w), int(left_eye.y * h))
        right_eye_px = (int(right_eye.x * w), int(right_eye.y * h))

        mid_x = (left_eye_px[0] + right_eye_px[0]) // 2
        mid_y = (left_eye_px[1] + right_eye_px[1]) // 2
        diff_x = (w // 2) - mid_x
        diff_y = (h // 2) - mid_y

        dist_px = np.linalg.norm(np.array(left_eye_px) - np.array(right_eye_px))
        a, b, c = coeffs
        distance_cm = a * dist_px**2 + b * dist_px + c
        distance_cm_rounded = int(round(distance_cm))

        gaze_results = gaze_pipeline.step(frame)
        if len(gaze_results.pitch) > 0:
            pitch = float(f"{gaze_results.pitch[0]:.2f}")
            yaw = float(f"{gaze_results.yaw[0]:.2f}")
        else:
            pitch, yaw = 0.0, 0.0

        feature_df = pd.DataFrame([[mid_x, mid_y, diff_x, diff_y,
                                    w, h, pitch, yaw, distance_cm_rounded,
                                    face_width, face_height]],
                                  columns=[
                                      "mid_x", "mid_y", "diff_x", "diff_y",
                                      "frame_width", "frame_height", "pitch", "yaw",
                                      "distance_cm", "face_width", "face_height"
                                  ])
        pred = clf.predict(feature_df)[0]
        prediction_text = str(pred)

    else:
        mid_x = mid_y = diff_x = diff_y = 0
        pitch = yaw = 0.0
        distance_cm_rounded = face_width = face_height = 0
        prediction_text = "No Face Detected"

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
        "face_height": face_height,
        "prediction": prediction_text
    }


# ----------------------------------------------------------
# Upload Video
# ----------------------------------------------------------
@app.route("/upload_video", methods=["POST"])
def upload_video():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    video_file = request.files["file"]
    filename = secure_filename(video_file.filename)

    base_name, _ = os.path.splitext(filename)
    video_dir = os.path.join(app.config["UPLOAD_FOLDER"], base_name)
    os.makedirs(video_dir, exist_ok=True)

    video_path = os.path.join(video_dir, filename)
    video_file.save(video_path)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_seconds = total_frames / fps
    cap.release()

    return jsonify({
        "filename": filename,
        "fps": fps,
        "total_frames": total_frames,
        "duration_seconds": round(duration_seconds, 2)
    })


# ----------------------------------------------------------
# Clear & Reprocess
# ----------------------------------------------------------
@app.route("/clear_video", methods=["POST"])
def clear_video():
    filename = request.json.get("filename")
    if not filename:
        return jsonify({"error": "Missing filename"}), 400

    base_name, _ = os.path.splitext(filename)
    video_dir = os.path.join(app.config["UPLOAD_FOLDER"], base_name)

    if os.path.exists(video_dir):
        shutil.rmtree(video_dir)

    return jsonify({"message": "Cleared successfully"})


# ----------------------------------------------------------
# Process Video
# ----------------------------------------------------------
@app.route("/process_video", methods=["GET"])
def process_video():
    try:
        filename = request.args.get("filename")
        if not filename:
            return jsonify({"error": "Missing filename"}), 400

        base_name, _ = os.path.splitext(filename)
        video_dir = os.path.join(app.config["UPLOAD_FOLDER"], base_name)
        csv_path = os.path.join(video_dir, f"{base_name}_features.csv")
        frame_dir = os.path.join(video_dir, "frames")
        os.makedirs(frame_dir, exist_ok=True)
        video_path = os.path.join(video_dir, filename)

        from_frame = request.args.get("from_frame", type=int)
        to_frame = request.args.get("to_frame", type=int)
        from_time = request.args.get("from_time", type=float)
        to_time = request.args.get("to_time", type=float)

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Convert time to frame range
        if from_time is not None and to_time is not None:
            from_frame = int(from_time * fps)
            to_frame = int(to_time * fps)

        if from_frame is None or to_frame is None:
            return jsonify({"error": "Provide frame or time range"}), 400

        # Load existing results
        if os.path.exists(csv_path):
            df_existing = pd.read_csv(csv_path)
            already_processed = set(df_existing["frame"].tolist()) if "frame" in df_existing else set()
        else:
            df_existing = pd.DataFrame()
            already_processed = set()

        results = []

        # -------------------------------
        # SAMPLE EVERY 30th FRAME ONLY
        # -------------------------------
        for frame_no in range(from_frame, min(to_frame + 1, total_frames)):
            if frame_no % 30 != 0:      # <-- Sampling logic
                continue

            if frame_no in already_processed:
                continue

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ret, frame = cap.read()
            if not ret:
                break

            result = process_frame(frame, frame_no, fps)
            img_name = f"{base_name}_{frame_no}.jpg"
            img_path = os.path.join(frame_dir, img_name)
            cv2.imwrite(img_path, frame)

            result["frame_image"] = f"/frames/{base_name}/{img_name}"
            results.append(result)

        cap.release()

        # Save combined CSV
        if results:
            df_new = pd.DataFrame(results)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            df_combined = df_combined.drop_duplicates(subset=["frame"]).sort_values("frame")
            df_combined.to_csv(csv_path, index=False)
        else:
            df_combined = df_existing

        # Filter results for output
        if not df_combined.empty and "frame" in df_combined.columns:
            df_filtered = df_combined[
                (df_combined["frame"] >= from_frame) &
                (df_combined["frame"] <= to_frame)
            ]

            # -------------------------------
            # ONLY DISPLAY 30th FRAMES
            # -------------------------------
            df_filtered = df_filtered[df_filtered["frame"] % 30 == 0]

        else:
            df_filtered = pd.DataFrame()

        return jsonify({
            "video": filename,
            "fps": fps,
            "total_frames": total_frames,
            "processed_frames": len(df_filtered),
            "data": df_filtered.to_dict(orient="records")
        })

    except Exception as e:
        logging.exception("Error in /process_video")
        return jsonify({"error": str(e)}), 500


@app.route("/frames/<video_name>/<frame_name>")
def serve_frame(video_name, frame_name):
    folder = os.path.join(app.config["UPLOAD_FOLDER"], video_name, "frames")
    return send_from_directory(folder, frame_name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
