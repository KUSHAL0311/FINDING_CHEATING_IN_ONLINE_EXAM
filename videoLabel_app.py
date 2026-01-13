#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import time
import shutil
import pandas as pd
from flask import Flask, render_template_string, Response, request, jsonify

app = Flask(__name__)

# -------------------- Global Variables --------------------
UPLOAD_FOLDER = "uploads"
FRAME_FOLDER = "static/frames"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FRAME_FOLDER, exist_ok=True)

ANNOTATION_FILE = "annotations.csv"
VIDEO_PATH = None
video_running = False
paused = False
fps = 0
total_frames = 0
annotations = []
cap = None
last_frame = None
frame_counter = -1
current_video_name = None

# ⭐ ADDED (SEEKING)
seek_pending = False
seek_to_frame = 0

# -------------------- HTML Templates --------------------
UPLOAD_HTML = """
<!doctype html>
<html lang="en">
<head>
<title>🎥 Enhanced Video Annotation Tool</title>
<style>
body { font-family:Arial; background:#f7f9fc; text-align:center; margin-top:40px; }
button { margin:10px; padding:10px 20px; font-size:16px; border:none; border-radius:6px; cursor:pointer; }
.cheat { background:#e74c3c; color:white; }
.notcheat { background:#27ae60; color:white; }
.stop { background:#f39c12; color:white; }
.review { background:#8e44ad; color:white; }
.pause { background:#3498db; color:white; }
.seek { background:#2c3e50; color:white; }
.info { font-size:18px; margin-top:10px; color:#333; }
.counter { font-size:18px; margin-top:10px; color:#333; }
</style>
</head>
<body>
<h2>🎥 Enhanced Video Annotation Tool</h2>

<form id="uploadForm" enctype="multipart/form-data">
  <input type="file" name="video" accept="video/*" required>
  <br><br>
  <button type="submit">Upload Video</button>
</form>

<div id="player" style="display:none;">
  <h3>Now Playing:</h3>
  <div class="info">
    File: <span id="videoName"></span><br>
    Frame: <span id="currentFrame">0</span> / <span id="totalFrames">0</span><br>
    FPS: <span id="fpsVal"></span>
  </div>

  <img id="videoStream" width="720" />

  <!-- ⭐ NEW SEEK BUTTONS -->
  <div>
    <button class="seek" onclick="seek(-5)">⏪ Back 5 min</button>
    <button class="seek" onclick="seek(5)">⏩ Forward 5 min</button>
  </div>

  <div>
    <button class="cheat" onclick="logEvent('Cheating')">Cheating</button>
    <button class="notcheat" onclick="logEvent('Not Cheating')">Not Cheating</button>
    <button class="pause" id="pauseBtn" onclick="togglePause()">⏸ Pause</button>
    <button class="stop" onclick="stopVideo()">🟥 Stop</button>
    <button class="review" onclick="window.location='/review'">📋 Review</button>
  </div>
  
  <div class="counter">
    Cheating: <span id="cheatCount">0</span> |
    Not Cheating: <span id="notCheatCount">0</span>
  </div>

  <p id="status"></p>
</div>

<script>
let cheatCount = 0;
let notCheatCount = 0;
let paused = false;

async function seek(min) {
  const res = await fetch('/seek', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({minutes: min})
  });

  const data = await res.json();
  document.getElementById('currentFrame').innerText = data.newFrame;
  document.getElementById('status').innerText = "⏩ Seeked to frame " + data.newFrame;
}

const form = document.getElementById('uploadForm');
form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const formData = new FormData(form);
  const res = await fetch('/upload', {method:'POST', body:formData});
  const data = await res.json();
  if(data.status === 'ok') {
    document.getElementById('player').style.display = 'block';
    document.getElementById('videoName').innerText = data.videoFileName;
    document.getElementById('totalFrames').innerText = data.totalFrames;
    document.getElementById('fpsVal').innerText = data.fps;
    document.getElementById('videoStream').src = '/video_feed?' + new Date().getTime();
    form.style.display = 'none';
  }
});

async function logEvent(label) {
  const res = await fetch('/log_event', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({label})
  });
  const data = await res.json();

  if(label === "Cheating") cheatCount++;
  else notCheatCount++;

  document.getElementById('cheatCount').innerText = cheatCount;
  document.getElementById('notCheatCount').innerText = notCheatCount;
  document.getElementById('currentFrame').innerText = data.frame;
}

async function togglePause() {
  paused = !paused;
  const res = await fetch('/pause', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({paused})
  });
  const data = await res.json();
  document.getElementById('pauseBtn').innerText = paused ? '▶️ Play' : '⏸ Pause';
}

async function stopVideo() {
  const res = await fetch('/stop', {method:'POST'});
  const data = await res.json();
  document.getElementById('videoStream').src = '';
}
</script>
</body>
</html>
"""

REVIEW_HTML = """
<!doctype html>
<html lang="en">
<head>
<title>📋 Review Annotations</title>
<style>
body { font-family:Arial; background:#f7f9fc; margin:40px; text-align:center; }
table { margin:auto; border-collapse:collapse; width:90%; background:white; box-shadow:0 0 10px rgba(0,0,0,0.1); }
th,td { padding:10px; border:1px solid #ddd; }
select { padding:6px; }
img { width:160px; border-radius:8px; }
button { margin:10px; padding:10px 20px; border:none; border-radius:6px; background:#27ae60; color:white; cursor:pointer; }
.backbtn { background:#3498db; }
.info { margin:15px; font-size:18px; color:#333; }
</style>
</head>
<body>
<h2>📋 Review & Edit Annotations</h2>

<div class="info">
  <strong>Video:</strong> {{ current_video_name }} <br>
  <strong>Total Frames:</strong> {{ total_frames }} | 
  <strong>FPS:</strong> {{ fps }}
</div>

<table>
<tr><th>Frame</th><th>Timestamp (s)</th><th>Label</th><th>Frame Image</th></tr>
{% for ann in annotations %}
<tr>
<td>{{ann.frame}}</td>
<td>{{ann.timestamp_sec}}</td>
<td>
  <select onchange="updateLabel({{loop.index0}}, this.value)">
    <option value="Cheating" {% if ann.label=='Cheating' %}selected{% endif %}>Cheating</option>
    <option value="Not Cheating" {% if ann.label=='Not Cheating' %}selected{% endif %}>Not Cheating</option>
  </select>
</td>
<td>
  <img src="{{ url_for('static', filename='frames/frame_' ~ ann.frame ~ '.jpg') }}">
</td>
</tr>
{% endfor %}
</table>

<div>
  <button class="backbtn" onclick="window.location='/'">⬅️ Back</button>
  <button onclick="saveAnnotations()">💾 Save</button>
</div>

<script>
async function updateLabel(index, value){
  await fetch('/update_label', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({index, value})
  });
}

async function saveAnnotations(){
  const res = await fetch('/save_annotations', {method:'POST'});
  const data = await res.json();
  alert(data.message);
}
</script>
</body>
</html>
"""

# -------------------- Routes --------------------
@app.route('/')
def index():
    return render_template_string(UPLOAD_HTML)

@app.route('/upload', methods=['POST'])
def upload():
    global VIDEO_PATH, annotations, cap, current_video_name, total_frames, fps
    file = request.files['video']
    if not file:
        return jsonify({"status": "error", "message": "No file uploaded"})

    current_video_name = file.filename
    VIDEO_PATH = os.path.join(UPLOAD_FOLDER, current_video_name)
    file.save(VIDEO_PATH)
    annotations.clear()

    # Reset frames folder
    if os.path.exists(FRAME_FOLDER):
        shutil.rmtree(FRAME_FOLDER)
    os.makedirs(FRAME_FOLDER, exist_ok=True)

    if cap:
        cap.release()

    cap_local = cv2.VideoCapture(VIDEO_PATH)
    fps = cap_local.get(cv2.CAP_PROP_FPS) or 25
    total_frames = int(cap_local.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_local.release()

    return jsonify({
        "status": "ok",
        "videoFileName": current_video_name,
        "totalFrames": total_frames,
        "fps": round(fps, 2)
    })

@app.route('/video_feed')
def video_feed():
    global cap, video_running, fps, VIDEO_PATH, last_frame, frame_counter, paused
    global seek_pending, seek_to_frame

    if not VIDEO_PATH:
        return "No video loaded", 404

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_delay = 1.0 / fps
    frame_counter = 0
    video_running = True
    paused = False

    def generate_frames():
        global last_frame, frame_counter, video_running, paused
        global seek_pending, seek_to_frame

        while video_running and cap.isOpened():

            if paused:
                time.sleep(0.1)
                continue

            # ⭐ SEEK FIX — MOVE TO FRAME IMMEDIATELY
            if seek_pending:
                cap.set(cv2.CAP_PROP_POS_FRAMES, seek_to_frame)
                frame_counter = seek_to_frame
                seek_pending = False

            success, frame = cap.read()
            if not success:
                break

            last_frame = frame.copy()
            frame_resized = cv2.resize(frame, (720, 480))
            _, buffer = cv2.imencode('.jpg', frame_resized)

            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                   + buffer.tobytes() + b'\r\n')

            frame_counter += 1
            time.sleep(frame_delay)

        cap.release()

    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/seek', methods=['POST'])
def seek():
    global frame_counter, paused, seek_pending, seek_to_frame, fps, total_frames

    data = request.get_json()
    minutes = data.get("minutes", 0)

    frames_to_shift = int(minutes * 60 * fps)
    new_frame = frame_counter + frames_to_shift
    new_frame = max(0, min(new_frame, total_frames - 1))

    seek_pending = True
    seek_to_frame = new_frame
    frame_counter = new_frame

    return jsonify({
        "status": "ok",
        "newFrame": new_frame
    })


@app.route('/pause', methods=['POST'])
def pause():
    global paused
    data = request.get_json()
    paused = data.get("paused", False)
    return jsonify({"status": "ok"})


@app.route('/log_event', methods=['POST'])
def log_event():
    global last_frame, frame_counter, fps, current_video_name
    data = request.get_json()
    label = data.get("label", "")
    frame_index = max(0, frame_counter - 1)
    timestamp_sec = round(frame_index / fps, 2)

    if last_frame is not None:
        frame_path = os.path.join(FRAME_FOLDER, f"frame_{frame_index}.jpg")
        cv2.imwrite(frame_path, last_frame)

        entry = {
            "videoFileName": current_video_name,
            "frame": frame_index,
            "timestamp_sec": timestamp_sec,
            "label": label
        }
        annotations.append(entry)
        return jsonify(entry)

    return jsonify({"status": "error"})


@app.route('/stop', methods=['POST'])
def stop():
    global video_running
    video_running = False
    return jsonify({"status": "ok"})


@app.route('/review')
def review():
    global annotations, current_video_name, total_frames, fps
    return render_template_string(REVIEW_HTML,
        annotations=annotations,
        current_video_name=current_video_name,
        total_frames=total_frames,
        fps=round(fps, 2)
    )


@app.route('/update_label', methods=['POST'])
def update_label():
    data = request.get_json()
    index = data.get("index")
    value = data.get("value")
    if 0 <= index < len(annotations):
        annotations[index]["label"] = value
    return jsonify({"status": "ok"})


@app.route('/save_annotations', methods=['POST'])
def save_annotations():
    if not annotations:
        return jsonify({"status": "error", "message": "No annotations."})

    df = pd.DataFrame(annotations)
    if os.path.exists(ANNOTATION_FILE):
        df.to_csv(ANNOTATION_FILE, mode='a', header=False, index=False)
    else:
        df.to_csv(ANNOTATION_FILE, index=False)

    try:
        if os.path.exists(FRAME_FOLDER):
            shutil.rmtree(FRAME_FOLDER)
            os.makedirs(FRAME_FOLDER, exist_ok=True)
    except:
        pass

    return jsonify({"status": "ok", "message": "Saved successfully"})


# -------------------- Run --------------------
if __name__ == '__main__':
    print("🚀 Open http://localhost:8888")
    app.run(host='0.0.0.0', port=8888, debug=False)
