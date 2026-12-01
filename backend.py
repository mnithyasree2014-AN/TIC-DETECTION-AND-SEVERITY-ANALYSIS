"""
NeuroTrace Backend — REAL CNN (OpenCV DNN face detector) + REAL trained ANN

This script ONLY serves requests. It does NOT train anything — it loads
the tic_ann.h5 file produced by train_ann.py. Run train_ann.py once first
(or whenever you want to retrain), then run this file to start the server.

SETUP
-----
1. Install dependencies:
     pip install flask flask-cors opencv-python numpy tensorflow

2. Make sure tic_ann.h5 (from train_ann.py) is in this same folder.

3. Run:
     python backend.py

   On first run, it will automatically download the small CNN model files
   (~10 MB total) from OpenCV's official GitHub repo. This needs internet
   access once; after that they're cached locally and it works offline.

4. Server starts at http://127.0.0.1:5000
"""

import base64
import time
import os
import urllib.request
from collections import deque

import numpy as np
import cv2
from flask import Flask, request, jsonify
from flask_cors import CORS

# =====================================================================
# MODULE 1 — INITIALIZATION
# =====================================================================
app = Flask(__name__)
CORS(app)

# --- Download the real pre-trained CNN face detector if not present ---
PROTOTXT_PATH = "deploy.prototxt"
MODEL_PATH = "res10_300x300_ssd_iter_140000.caffemodel"
PROTOTXT_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt"
MODEL_URL = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"


def ensure_cnn_model_files():
    try:
        if not os.path.exists(PROTOTXT_PATH):
            print("[CNN] Downloading face detector config (deploy.prototxt)...")
            urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
        if not os.path.exists(MODEL_PATH):
            print("[CNN] Downloading face detector weights (~10MB, one-time)...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        return True
    except Exception as e:
        print(f"[CNN] Could not download model files automatically: {e}")
        print(f"[CNN] Please manually download these two files into this folder:")
        print(f"      {PROTOTXT_URL}")
        print(f"      {MODEL_URL}")
        return False


cnn_ready = ensure_cnn_model_files()
face_net = None
if cnn_ready:
    try:
        face_net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)
        print("[CNN] Face detector CNN loaded successfully.")
    except Exception as e:
        print(f"[CNN] Failed to load model: {e}")
        cnn_ready = False

# Haar cascades for eye/mouth localization within the CNN's face box
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")

TH = {
    "ear": 0.24,
    "mar": 0.55,
    "yaw_jerk": 12.0,
    "shake_window": 15,
    "zigzag_window": 15,
}

state = {
    "last_yaw": 0.0,
    "yaw_history": deque(maxlen=TH["shake_window"]),
    "nose_history": deque(maxlen=TH["zigzag_window"]),
    "blink_latched": False,
    "yawn_latched": False,
    "counts": {"blink": 0, "yawn": 0, "jerk": 0, "shake": 0, "zigzag": 0},
    "session_start": time.time(),
}


# =====================================================================
# MODULE 3 — PREPROCESSING
# =====================================================================
def decode_and_preprocess(base64_image: str):
    img_bytes = base64.b64decode(base64_image.split(",")[-1])
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    return cv2.resize(frame, (480, 360))


# =====================================================================
# MODULE 4A — FEATURE EXTRACTION (REAL CNN: OpenCV DNN SSD face detector)
# =====================================================================
def detect_face_cnn(frame):
    """Runs the real pre-trained CNN to find the face bounding box."""
    if not cnn_ready or face_net is None:
        return None
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()

    best_conf = 0.0
    best_box = None
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5 and confidence > best_conf:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                best_conf = confidence
                best_box = (x1, y1, x2 - x1, y2 - y1)
    return best_box


def run_feature_extraction(frame):
    """Module 4A — face box from the real CNN, then EAR/MAR/yaw approximated
    from eye/mouth cascades within that box."""
    h, w = frame.shape[:2]
    box = detect_face_cnn(frame)
    if box is None:
        return None

    fx, fy, fw, fh = box
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_roi_gray = gray[fy:fy + fh, fx:fx + fw]
    if face_roi_gray.size == 0:
        return None

    # --- Eyes -> approximate EAR ---
    eyes = eye_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.15, minNeighbors=8, minSize=(15, 15))
    if len(eyes) >= 2:
        avg_eye_h = np.mean([ey[3] for ey in eyes[:2]])
        ear = np.clip(avg_eye_h / fh, 0.10, 0.45)
    elif len(eyes) == 1:
        ear = np.clip(eyes[0][3] / fh, 0.10, 0.45) * 0.85
    else:
        ear = 0.15

    # --- Mouth -> approximate MAR ---
    mouth_region = face_roi_gray[int(fh * 0.55):fh, :]
    smiles = smile_cascade.detectMultiScale(mouth_region, scaleFactor=1.6, minNeighbors=18, minSize=(20, 15))
    if len(smiles) > 0:
        mh = max(s[3] for s in smiles)
        mar = np.clip(mh / fh * 1.8, 0.15, 0.9)
    else:
        mar = 0.25

    # --- Head yaw approximation from face-center horizontal position ---
    face_center_x = (fx + fw / 2.0) / w
    yaw = (face_center_x - 0.5) * 90.0

    nose_x = face_center_x
    nose_y = (fy + fh * 0.55) / h

    return {"ear": float(ear), "mar": float(mar), "yaw": float(yaw), "nose_x": float(nose_x), "nose_y": float(nose_y)}


# =====================================================================
# MODULE 4B — CLASSIFICATION (REAL trained ANN, loaded from tic_ann.h5)
# =====================================================================
CLASS_NAMES = ["Normal", "Drowsy", "Suspicious"]
ANN_PATH = "tic_ann.h5"
ann_model = None
ann_ready = False

if os.path.exists(ANN_PATH):
    try:
        import tensorflow as tf
        ann_model = tf.keras.models.load_model(ANN_PATH)
        ann_ready = True
        print(f"[ANN] Loaded trained model from {ANN_PATH}")
    except Exception as e:
        print(f"[ANN] Failed to load {ANN_PATH}: {e}")
else:
    print(f"[ANN] {ANN_PATH} not found — run train_ann.py first.")


def classify_with_ann(features):
    if not ann_ready:
        return {"behavior_class": "Unavailable", "confidence": 0.0}
    vec = np.array([[features["ear"], features["mar"], features["yaw"] / 90.0,
                      features["nose_x"], features["nose_y"]]], dtype=np.float32)
    probs = ann_model.predict(vec, verbose=0)[0]
    class_idx = int(np.argmax(probs))
    return {"behavior_class": CLASS_NAMES[class_idx], "confidence": round(float(probs[class_idx]), 3)}


# =====================================================================
# MODULE 5 — EVENT DETECTION
# =====================================================================
def detect_events(features):
    events_fired = []
    if features["ear"] < TH["ear"]:
        if not state["blink_latched"]:
            state["counts"]["blink"] += 1; events_fired.append("blink"); state["blink_latched"] = True
    else:
        state["blink_latched"] = False

    if features["mar"] > TH["mar"]:
        if not state["yawn_latched"]:
            state["counts"]["yawn"] += 1; events_fired.append("yawn"); state["yawn_latched"] = True
    else:
        state["yawn_latched"] = False

    if abs(features["yaw"] - state["last_yaw"]) > TH["yaw_jerk"]:
        state["counts"]["jerk"] += 1; events_fired.append("jerk")
    state["last_yaw"] = features["yaw"]
    state["yaw_history"].append(features["yaw"])

    if len(state["yaw_history"]) == state["yaw_history"].maxlen:
        signs = [1 if y > 3 else (-1 if y < -3 else 0) for y in state["yaw_history"]]
        flips = sum(1 for i in range(1, len(signs)) if signs[i] != 0 and signs[i] == -signs[i - 1])
        if flips >= 4:
            state["counts"]["shake"] += 1; events_fired.append("shake"); state["yaw_history"].clear()

    state["nose_history"].append(features["nose_x"])
    if len(state["nose_history"]) == state["nose_history"].maxlen:
        vals = list(state["nose_history"])
        diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        direction_changes = sum(1 for i in range(1, len(diffs)) if diffs[i] * diffs[i - 1] < 0)
        if direction_changes >= 6:
            state["counts"]["zigzag"] += 1; events_fired.append("zigzag"); state["nose_history"].clear()

    return events_fired


# =====================================================================
# MODULE 7 & 8 — FINAL COMPUTATION + RISK ASSESSMENT
# =====================================================================
WEIGHTS = {"blink": 0.5, "yawn": 1.5, "jerk": 2.0, "shake": 2.0, "zigzag": 2.5}


def compute_risk():
    elapsed_minutes = max((time.time() - state["session_start"]) / 60.0, 1 / 60)
    weighted_sum = sum((state["counts"][k] / elapsed_minutes) * WEIGHTS[k] for k in state["counts"])
    score = min(100, round(weighted_sum * 4))
    level = "High" if score > 65 else "Moderate" if score > 30 else "Low"
    return {"level": level, "score": score}


# =====================================================================
# MODULE 9 — RESULT DISPLAY (API endpoint)
# =====================================================================
@app.route("/analyze_frame", methods=["POST"])
def analyze_frame():
    data = request.get_json(force=True)
    if "image" not in data:
        return jsonify({"error": "no image provided"}), 400
    frame = decode_and_preprocess(data["image"])
    if frame is None:
        return jsonify({"error": "could not decode image"}), 400

    features = run_feature_extraction(frame)
    if features is None:
        return jsonify({"face_detected": False, "events": state["counts"], "risk": compute_risk()})

    classification = classify_with_ann(features)
    events_fired = detect_events(features)
    risk = compute_risk()

    return jsonify({
        "face_detected": True,
        "features": {k: round(v, 3) for k, v in features.items()},
        "classification": classification,
        "events_fired_this_frame": events_fired,
        "events": state["counts"],
        "risk": risk,
        "ann_ready": ann_ready,
        "cnn_ready": cnn_ready,
    })


@app.route("/reset_session", methods=["POST"])
def reset_session():
    state["counts"] = {"blink": 0, "yawn": 0, "jerk": 0, "shake": 0, "zigzag": 0}
    state["session_start"] = time.time()
    state["yaw_history"].clear()
    state["nose_history"].clear()
    return jsonify({"status": "session reset"})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "ann_ready": ann_ready, "cnn_ready": cnn_ready})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)