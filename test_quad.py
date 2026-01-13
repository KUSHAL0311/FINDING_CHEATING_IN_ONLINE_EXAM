#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import joblib
import torch
import numpy as np
import pandas as pd
import mediapipe as mp
from flask import (
    Flask, render_template, request, redirect,
    flash, url_for, send_from_directory
)
from werkzeug.utils import secure_filename
from l2cs import Pipeline
import logging
import uuid
import shutil
import atexit
import warnings
import json
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf.symbol_database")

# ------------------- Config -------------------
APP_NAME = "quad_app"
UPLOAD_FOLDER = "uploads_quad"
OUTPUT_FOLDER = "outputs_quad"
TEMPLATE_FOLDER = "templates_quad_app"
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "webm", "avi", "mkv"}
ALLOWED_MODEL_EXTENSIONS = {"pkl"}

TRAINED_FEATURE_NAMES = [
    "mid_x", "mid_y", "diff_x", "diff_y", "frame_width", "frame_height",
    "pitch", "yaw", "distance_cm", "face_width", "face_height"
]

app = Flask(__name__, template_folder=TEMPLATE_FOLDER)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER
app.secret_key = "supersecretkey-" + uuid.uuid4().hex[:6]

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(TEMPLATE_FOLDER, exist_ok=True)
os.makedirs("static", exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")


# ------------------- Helper Functions -------------------
def allowed_file(filename, filetype="video"):
    if filetype == "video":
        return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS
    elif filetype == "model":
        return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_MODEL_EXTENSIONS
    return False


def cleanup_folder(folder):
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(folder, exist_ok=True)
    logging.info(f"Cleaned folder: {folder}")


def cleanup_all():
    cleanup_folder(UPLOAD_FOLDER)
    cleanup_folder(OUTPUT_FOLDER)


atexit.register(cleanup_all)


@app.route("/outputs_quad/<path:filename>")
def outputs_quad(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


# ------------------- Video Processing -------------------
def process_video(video_path, model_path, fps=30):
    """Process video frames using gaze + decision tree classifier."""
    clf = joblib.load(model_path)
    gaze_pipeline = Pipeline(weights='./models/L2CSNet_gaze360.pkl', arch='ResNet50', device=torch.device('cpu'))
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

    output_csv = os.path.join(OUTPUT_FOLDER, f"results_{uuid.uuid4().hex}.csv")
    header = ["time", "frame", "mid_x", "mid_y", "diff_x", "diff_y",
              "frame_width", "frame_height", "pitch", "yaw",
              "distance_cm", "face_width", "face_height", "prediction"]
    pd.DataFrame(columns=header).to_csv(output_csv, index=False)

    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30.0

    frame_number = 0
    frames_preview = []
    feature_names = TRAINED_FEATURE_NAMES

    # user FPS controls sampling interval
    frame_interval = max(int(fps), 1)
    logging.info(f"Video FPS={video_fps:.2f}, Sampling every {frame_interval} frames (user input={fps})")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # process every Nth frame based on given FPS
        if frame_number % frame_interval != 0:
            frame_number += 1
            continue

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
            distance_cm_rounded = int(dist_px / 10)
            gaze_results = gaze_pipeline.step(frame)
            pitch = float(f"{gaze_results.pitch[0]:.2f}") if len(gaze_results.pitch) > 0 else 0.0
            yaw = float(f"{gaze_results.yaw[0]:.2f}") if len(gaze_results.yaw) > 0 else 0.0
            features = [[mid_x, mid_y, diff_x, diff_y, w, h, pitch, yaw, distance_cm_rounded, face_width, face_height]]
            pred = clf.predict(pd.DataFrame(features, columns=feature_names))[0]
        else:
            mid_x = mid_y = diff_x = diff_y = pitch = yaw = 0
            distance_cm_rounded = face_width = face_height = 0
            pred = "No Face Detected"

        current_time = round(frame_number / video_fps, 2)
        result = {
            "time": float(current_time),
            "frame": int(frame_number),
            "mid_x": int(mid_x),
            "mid_y": int(mid_y),
            "diff_x": int(diff_x),
            "diff_y": int(diff_y),
            "frame_width": int(w),
            "frame_height": int(h),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "distance_cm": int(distance_cm_rounded),
            "face_width": int(face_width),
            "face_height": int(face_height),
            "prediction": str(pred)
        }

        pd.DataFrame([result]).to_csv(output_csv, mode='a', header=False, index=False)

        color = (0, 0, 255) if pred == "Cheating" else (0, 255, 0)
        overlay = f"Frame: {frame_number} | Time: {current_time}s | Pred: {pred}"
        cv2.putText(frame, overlay, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        preview_path = os.path.join(OUTPUT_FOLDER, f"frame_{frame_number}.jpg")
        cv2.imwrite(preview_path, frame)
        frames_preview.append({
            "img": f"/outputs_quad/{os.path.basename(preview_path)}",
            **result
        })

        frame_number += 1

    cap.release()
    logging.info(f"Processed {len(frames_preview)} frames at sampling interval {frame_interval}")
    return output_csv, frames_preview


# ------------------- Routes -------------------
@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    if "video" not in request.files or "model" not in request.files:
        flash("Please upload both video and model files.")
        return redirect(url_for("index"))

    video_file = request.files["video"]
    model_file = request.files["model"]
    requested_fps = int(request.form.get("fps", 30))

    if video_file.filename == "" or model_file.filename == "":
        flash("Files not selected.")
        return redirect(url_for("index"))

    if not allowed_file(video_file.filename, "video") or not allowed_file(model_file.filename, "model"):
        flash("Invalid file types.")
        return redirect(url_for("index"))

    cleanup_all()

    video_path = os.path.join(UPLOAD_FOLDER, secure_filename(video_file.filename))
    model_path = os.path.join(UPLOAD_FOLDER, secure_filename(model_file.filename))
    video_file.save(video_path)
    model_file.save(model_path)

    try:
        csv_path, frames_meta = process_video(video_path, model_path, requested_fps)
    except Exception as e:
        logging.exception("Error while processing video:")
        flash(f"Processing failed: {e}")
        return redirect(url_for("index"))

    # --- FIX JSON Serialization ---
    def to_serializable(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        else:
            return obj

    meta_name = f"meta_{uuid.uuid4().hex[:8]}.json"
    meta_path = os.path.join(OUTPUT_FOLDER, meta_name)
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump({"csv": os.path.basename(csv_path), "frames": frames_meta}, mf, default=to_serializable, indent=2)

    return render_template("results.html", meta_file=os.path.basename(meta_path))


@app.route("/meta/<path:meta_filename>")
def meta(meta_filename):
    return send_from_directory(OUTPUT_FOLDER, meta_filename)


@app.route("/download_csv/<path:csv_filename>")
def download_csv(csv_filename):
    return send_from_directory(OUTPUT_FOLDER, csv_filename, as_attachment=True)


@app.route("/clear", methods=["POST"])
def clear_and_back():
    cleanup_all()
    return redirect(url_for("index"))


# ------------------- Run -------------------
if __name__ == "__main__":
    logging.info("Starting Quad App - http://127.0.0.1:5000")
    try:
        app.run(debug=True)
    finally:
        cleanup_all()
