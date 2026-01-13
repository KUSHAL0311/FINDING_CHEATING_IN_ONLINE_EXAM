#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import json
import uuid
import torch
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from flask import Flask, render_template_string, request, redirect, url_for, session, send_from_directory
from l2cs import Pipeline
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf.symbol_database")

# -------------------- Flask Setup --------------------
app = Flask(__name__)
app.secret_key = "quadrant_secret_key"

# Base directories
UPLOAD_FOLDER = "uploads"
FRAMES_FOLDER = "frames"
CORRECTED_FOLDER = "corrected_annotations"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FRAMES_FOLDER, exist_ok=True)
os.makedirs(CORRECTED_FOLDER, exist_ok=True)

# -------------------- Mediapipe + Gaze Setup --------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
gaze_pipeline = Pipeline(weights='./models/L2CSNet_gaze360.pkl', arch='ResNet50', device=torch.device('cpu'))

distance_df = pd.read_csv("./models/distance_xy.csv")
coeffs = np.polyfit(distance_df["distance_pixel"], distance_df["distance_cm"], 2)

# -------------------- Helpers --------------------
def normalize_label(raw):
    if pd.isna(raw):
        return "Unknown"
    s = str(raw).lower().strip()
    if "not" in s or s in ["0", "false"]:
        return "Not Cheating"
    if "cheat" in s or s in ["1", "true"]:
        return "Cheating"
    return s

def map_pred(pred):
    if str(pred) == "1":
        return "Cheating"
    if str(pred) == "0":
        return "Not Cheating"
    return "Unknown"

# -------------------- Routes --------------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        ann_file = request.files.get("annotations")
        vid_file = request.files.get("video")
        model_file = request.files.get("model")

        if not all([ann_file, vid_file, model_file]):
            return "Please upload all files (video, annotations, model)!", 400

        ann_path = os.path.join(UPLOAD_FOLDER, ann_file.filename)
        vid_path = os.path.join(UPLOAD_FOLDER, vid_file.filename)
        model_path = os.path.join(UPLOAD_FOLDER, model_file.filename)

        ann_file.save(ann_path)
        vid_file.save(vid_path)
        model_file.save(model_path)

        session["ann_path"] = ann_path
        session["vid_path"] = vid_path
        session["model_path"] = model_path

        return render_template_string(PROCESSING_HTML)

    return render_template_string(UPLOAD_HTML)

@app.route("/process")
def process_video():
    ann_path = session.get("ann_path")
    vid_path = session.get("vid_path")
    model_path = session.get("model_path")

    if not all([ann_path, vid_path, model_path]):
        return redirect(url_for("index"))

    df = pd.read_csv(ann_path)
    df.columns = df.columns.str.strip()

    if "frame" not in df.columns:
        return "Error: 'frame' column not found in annotation CSV.", 400

    df = df.dropna(subset=["frame"])

    video_filename = os.path.basename(vid_path)
    if "videoFileName" in df.columns:
        df = df[df["videoFileName"] == video_filename]

    if df.empty:
        return f"No rows found for {video_filename}", 400

    clf = joblib.load(model_path)
    cap = cv2.VideoCapture(vid_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30

    results = []

    for _, row in df.iterrows():
        try:
            fno = int(row["frame"])
        except Exception:
            continue

        label = normalize_label(row.get("label"))
        timestamp = round(fno / fps, 2)

        cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results_mp = face_mesh.process(rgb)
        if not results_mp.multi_face_landmarks:
            continue

        landmarks = results_mp.multi_face_landmarks[0]
        xs = [lm.x * w for lm in landmarks.landmark]
        ys = [lm.y * h for lm in landmarks.landmark]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        face_width = int(x_max - x_min)
        face_height = int(y_max - y_min)

        # Guard against missing landmark indices
        try:
            leye = landmarks.landmark[468]
            reye = landmarks.landmark[473]
            le = (int(leye.x * w), int(leye.y * h))
            re = (int(reye.x * w), int(reye.y * h))
        except Exception:
            # fallback - approximate with central landmark
            cen = landmarks.landmark[1]
            le = re = (int(cen.x * w), int(cen.y * h))

        mid_x = (le[0] + re[0]) // 2
        mid_y = (le[1] + re[1]) // 2
        diff_x = (w // 2) - mid_x
        diff_y = (h // 2) - mid_y

        dist_px = np.linalg.norm(np.array(le) - np.array(re))
        a, b, c = coeffs
        distance_cm = a * dist_px**2 + b * dist_px + c

        gaze = gaze_pipeline.step(frame)
        if hasattr(gaze, "pitch") and len(gaze.pitch) > 0:
            pitch = float(f"{gaze.pitch[0]:.2f}")
            yaw = float(f"{gaze.yaw[0]:.2f}")
        else:
            pitch, yaw = 0.0, 0.0

        features = pd.DataFrame([[mid_x, mid_y, diff_x, diff_y, w, h, pitch, yaw, distance_cm, face_width, face_height]],
                                columns=["mid_x", "mid_y", "diff_x", "diff_y", "frame_width", "frame_height",
                                         "pitch", "yaw", "distance_cm", "face_width", "face_height"])
        if hasattr(clf, "feature_names_in_"):
            try:
                features = features[clf.feature_names_in_]
            except Exception:
                # if feature mismatch, keep original ordering
                pass
        try:
            raw_pred = clf.predict(features)[0]
            pred = map_pred(raw_pred)
        except Exception:
            pred = "Unknown"

        correct_flag = (pred == label)

        frame_file = f"frame_{fno}.jpg"
        frame_path = os.path.join(FRAMES_FOLDER, frame_file)
        cv2.putText(frame, f"Pred: {pred}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 0) if correct_flag else (0, 0, 255), 2)
        cv2.imwrite(frame_path, frame)

        results.append({
            "frame_no": fno,
            "timestamp": timestamp,
            "annotation_label": label,
            "predicted_label": pred,
            "correct_flag": correct_flag,
            "image": frame_file
        })

    cap.release()

    json_path = os.path.join(CORRECTED_FOLDER, f"{video_filename}_results.json")
    corrected_path = os.path.join(CORRECTED_FOLDER, f"{video_filename}_corrected.csv")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(results).to_csv(corrected_path, index=False)

    session["results_path"] = json_path
    session["corrected_path"] = corrected_path
    session["current_index"] = 0

    return redirect(url_for("show_frame"))

@app.route("/show_frame")
def show_frame():
    results_path = session.get("results_path")
    if not results_path or not os.path.exists(results_path):
        return redirect(url_for("index"))

    with open(results_path, "r") as f:
        frames = json.load(f)

    idx = int(session.get("current_index", 0))
    idx = max(0, min(idx, len(frames) - 1))
    current = frames[idx]
    total = len(frames)

    correct_predictions = sum(1 for fr in frames if fr.get("correct_flag"))
    accuracy = round((correct_predictions / total) * 100, 2) if total > 0 else 0.0

    return render_template_string(FRAME_VIEW_HTML,
                                  frame=current,
                                  index=idx,
                                  total=total,
                                  correct_predictions=correct_predictions,
                                  accuracy=accuracy)

@app.route("/next")
def next_frame():
    with open(session["results_path"], "r") as f:
        frames = json.load(f)
    total = len(frames)
    idx = session.get("current_index", 0)
    if idx < total - 1:
        session["current_index"] = idx + 1
    return redirect(url_for("show_frame"))

@app.route("/prev")
def prev_frame():
    idx = session.get("current_index", 0)
    session["current_index"] = max(0, idx - 1)
    return redirect(url_for("show_frame"))

@app.route("/summary")
def summary():
    results_path = session.get("results_path")
    if not results_path or not os.path.exists(results_path):
        return redirect(url_for("index"))

    with open(results_path, "r") as f:
        frames = json.load(f)

    total = len(frames)
    correct = sum(1 for fr in frames if fr.get("correct_flag"))
    accuracy = round((correct / total) * 100, 2) if total > 0 else 0.0

    # ---- Enhanced Summary Counts ----
    cheating_total = sum(1 for fr in frames if fr.get("annotation_label") == "Cheating")
    not_cheating_total = sum(1 for fr in frames if fr.get("annotation_label") == "Not Cheating")

    correct_cheating = sum(1 for fr in frames
                           if fr.get("annotation_label") == "Cheating" and fr.get("predicted_label") == "Cheating")

    correct_not_cheating = sum(1 for fr in frames
                               if fr.get("annotation_label") == "Not Cheating" and fr.get("predicted_label") == "Not Cheating")

    wrong_cheating = cheating_total - correct_cheating
    wrong_not_cheating = not_cheating_total - correct_not_cheating

    # If there are unknown labels, they are ignored in the class breakdown
    return render_template_string(SUMMARY_HTML,
                                  frames=frames,
                                  accuracy=accuracy,
                                  cheating_total=cheating_total,
                                  not_cheating_total=not_cheating_total,
                                  correct_cheating=correct_cheating,
                                  correct_not_cheating=correct_not_cheating,
                                  wrong_cheating=wrong_cheating,
                                  wrong_not_cheating=wrong_not_cheating)

@app.route("/save_annotations", methods=["POST"])
def save_annotations():
    data = request.get_json()
    results_path = session.get("results_path")

    if not data or not results_path or not os.path.exists(results_path):
        return {"message": "Error: Missing data or session."}, 400

    with open(results_path, "r") as f:
        results = json.load(f)

    for i, row in enumerate(results):
        if i < len(data):
            # update only annotation_label (keep other fields)
            row["annotation_label"] = data[i].get("annotation_label", row.get("annotation_label"))

    updated_json_path = os.path.join(CORRECTED_FOLDER, "final_corrected.json")
    updated_csv_path = os.path.join(CORRECTED_FOLDER, "final_corrected.csv")
    with open(updated_json_path, "w") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(results).to_csv(updated_csv_path, index=False)

    session["corrected_path"] = updated_csv_path
    return {"message": "✅ Annotations updated and saved successfully!"}

@app.route("/frames/<filename>")
def serve_frame(filename):
    return send_from_directory(FRAMES_FOLDER, filename)

@app.route("/download_corrected")
def download_corrected():
    corrected_path = session.get("corrected_path")
    if corrected_path and os.path.exists(corrected_path):
        directory = os.path.dirname(corrected_path)
        filename = os.path.basename(corrected_path)
        return send_from_directory(directory, filename, as_attachment=True)
    return "No corrected file found."

# -------------------- HTML Templates --------------------
UPLOAD_HTML = """<!doctype html><html><body>
<h2>Upload Files</h2>
<form method="POST" enctype="multipart/form-data">
Video: <input type="file" name="video"><br>
Annotations (CSV): <input type="file" name="annotations"><br>
Model (.pkl): <input type="file" name="model"><br>
<button type="submit">Upload & Process</button>
</form></body></html>"""

PROCESSING_HTML = """<html><head><meta http-equiv="refresh" content="1;url=/process"></head>
<body><h3>Processing video frames...</h3></body></html>"""

FRAME_VIEW_HTML = """
<!doctype html>
<html lang="en">
<head>
<title>Frame Viewer</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
</head>
<body class="bg-light">
<div class="container mt-4">
  <div class="card p-4 shadow-sm">
    <h4 class="text-center mb-3">Frame Comparison</h4>
    <div class="row">
      <div class="col-md-7 text-center">
        <img src="{{ url_for('serve_frame', filename=frame.image) }}" class="img-fluid rounded border">
      </div>
      <div class="col-md-5">
        <p><b>Frame:</b> {{frame.frame_no}}</p>
        <p><b>Timestamp:</b> {{frame.timestamp}} sec</p>
        <p><b>Annotation:</b> {{frame.annotation_label}}</p>
        <p><b>Prediction:</b>
          <span class="{% if frame.correct_flag %}text-success{% else %}text-danger{% endif %}">
            {{frame.predicted_label}}
          </span>
        </p>
        <p><b>Accuracy:</b> {{accuracy}}%</p>
        <p><b>✅ Correct Predictions:</b> {{correct_predictions}} / {{total}}</p>
        <div>
          <a href="{{ url_for('prev_frame') }}" class="btn btn-outline-secondary">⬅ Prev</a>
          <a href="{{ url_for('next_frame') }}" class="btn btn-outline-primary">Next ➡</a>
          <a href="{{ url_for('summary') }}" class="btn btn-success">📊 Summary</a>
          <a href="{{ url_for('download_corrected') }}" class="btn btn-info">⬇️ CSV</a>
        </div>
      </div>
    </div>
    <p class="text-center text-muted mt-3">Frame {{index+1}} / {{total}}</p>
  </div>
</div>
</body>
</html>
"""

SUMMARY_HTML = """
<!doctype html>
<html lang="en">
<head>
<title>Summary & Correction</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
<style>
img.thumb { width: 120px; height: auto; border-radius: 6px; border: 1px solid #ddd; }
select.editable { width: 140px; padding: 4px; border: 1px solid #ccc; border-radius: 4px; }
</style>
</head>
<body class="bg-light">
<div class="container mt-4">

  <div class="card p-3 shadow-sm mb-3">
    <h4 class="text-center mb-2">📊 Frame Summary & Label Correction</h4>
    <p class="text-center text-muted">
      Overall Accuracy: <b>{{accuracy}}%</b><br>
      ✅ Correct Predictions: <b>{{frames|selectattr('correct_flag', 'equalto', True)|list|length}}</b> / {{frames|length}}
    </p>

    <!-- NEW Summary Analytics Card (placed above frames table) -->
    <div class="card p-3 mb-3">
      <h5 class="text-center">📌 Annotation & Prediction Breakdown</h5>
      <table class="table table-bordered table-striped mt-3">
        <thead class="table-secondary">
          <tr>
            <th>Category</th>
            <th>Total Annotations</th>
            <th>Correct Predictions</th>
            <th>Incorrect Predictions</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><b>Cheating</b></td>
            <td>{{ cheating_total }}</td>
            <td>{{ correct_cheating }}</td>
            <td>{{ wrong_cheating }}</td>
          </tr>
          <tr>
            <td><b>Not Cheating</b></td>
            <td>{{ not_cheating_total }}</td>
            <td>{{ correct_not_cheating }}</td>
            <td>{{ wrong_not_cheating }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <!-- END NEW Summary Analytics Card -->

    <form id="correctionForm">
      <table class="table table-bordered table-striped align-middle">
        <thead class="table-primary">
          <tr>
            <th>Frame</th>
            <th>Preview</th>
            <th>Timestamp (s)</th>
            <th>Annotation (Editable)</th>
            <th>Prediction</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {% for fr in frames %}
          <tr>
            <td>{{fr.frame_no}}</td>
            <td><img src="{{ url_for('serve_frame', filename=fr.image) }}" class="thumb"></td>
            <td>{{fr.timestamp}}</td>
            <td>
              <select name="annotation_{{loop.index0}}" class="editable">
                <option value="Cheating" {% if fr.annotation_label == 'Cheating' %}selected{% endif %}>Cheating</option>
                <option value="Not Cheating" {% if fr.annotation_label == 'Not Cheating' %}selected{% endif %}>Not Cheating</option>
              </select>
            </td>
            <td>{{fr.predicted_label}}</td>
            <td>{% if fr.correct_flag %}✅{% else %}❌{% endif %}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>

      <div class="text-center mt-3">
        <button type="button" class="btn btn-success" onclick="saveChanges()">💾 Save All Changes</button>
        <a href="{{ url_for('show_frame') }}" class="btn btn-secondary">⬅ Back</a>
      </div>
    </form>
  </div>
</div>

<script>
function saveChanges() {
    const rows = document.querySelectorAll('tbody tr');
    const updated = [];
    rows.forEach((row, idx) => {
        const annotation = row.querySelector('select').value;
        updated.push({
            frame_no: row.children[0].innerText,
            timestamp: row.children[2].innerText,
            annotation_label: annotation,
            predicted_label: row.children[4].innerText,
            status: row.children[5].innerText
        });
    });

    fetch('/save_annotations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(updated)
    })
    .then(res => res.json())
    .then(data => {
        alert(data.message);
        window.location.reload();
    })
    .catch(err => alert('Error saving annotations: ' + err));
}
</script>
</body>
</html>
"""

# -------------------- Run --------------------
if __name__ == "__main__":
    app.run(debug=True)
