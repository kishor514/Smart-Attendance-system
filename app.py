import os
import cv2
import json
import base64
import numpy as np
import pandas as pd
from datetime import datetime, date
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import pickle
import re

app = Flask(__name__)
CORS(app)

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "data", "faces")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "data", "attendance")
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_model.pkl")
STUDENTS_DB = os.path.join(BASE_DIR, "data", "students.json")

os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(ATTENDANCE_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ─── Helpers ────────────────────────────────────────────────────────────────

def load_students():
    if os.path.exists(STUDENTS_DB):
        with open(STUDENTS_DB, "r") as f:
            return json.load(f)
    return {}

def save_students(data):
    with open(STUDENTS_DB, "w") as f:
        json.dump(data, f, indent=2)

def decode_image(b64_string):
    """Decode base64 image to numpy array."""
    b64_string = re.sub(r'^data:image/\w+;base64,', '', b64_string)
    img_bytes = base64.b64decode(b64_string)
    np_arr = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

def detect_face(image):
    """Detect and return face ROI as grayscale 100x100."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, None
    x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
    face_roi = gray[y:y+h, x:x+w]
    face_roi = cv2.resize(face_roi, (100, 100))
    return face_roi, (x, y, w, h)

def train_model():
    """Train LBPH face recognizer from stored face images."""
    students = load_students()
    if not students:
        return False
    
    faces, labels = [], []
    label_map = {}
    
    for idx, (reg_no, info) in enumerate(students.items()):
        face_folder = os.path.join(FACES_DIR, reg_no)
        if not os.path.exists(face_folder):
            continue
        label_map[idx] = reg_no
        for img_file in os.listdir(face_folder):
            img_path = os.path.join(face_folder, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (100, 100))
                faces.append(img)
                labels.append(idx)
    
    if not faces:
        return False
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_PATH.replace(".pkl", ".yml"))
    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(label_map, f)
    
    return True

def load_recognizer():
    yml_path = MODEL_PATH.replace(".pkl", ".yml")
    if not os.path.exists(yml_path) or not os.path.exists(MODEL_PATH):
        return None, None
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(yml_path)
    with open(MODEL_PATH, "rb") as f:
        label_map = pickle.load(f)
    return recognizer, label_map

def get_today_attendance():
    today = date.today().strftime("%Y-%m-%d")
    att_file = os.path.join(ATTENDANCE_DIR, f"{today}.json")
    if os.path.exists(att_file):
        with open(att_file, "r") as f:
            return json.load(f)
    return {}

def save_today_attendance(data):
    today = date.today().strftime("%Y-%m-%d")
    att_file = os.path.join(ATTENDANCE_DIR, f"{today}.json")
    with open(att_file, "w") as f:
        json.dump(data, f, indent=2)

# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/register", methods=["POST"])
def register_student():
    data = request.json
    reg_no = data.get("reg_no", "").strip().upper()
    name = data.get("name", "").strip()
    department = data.get("department", "").strip()
    images = data.get("images", [])  # list of base64 images
    
    if not reg_no or not name:
        return jsonify({"success": False, "message": "Register number and name are required"}), 400
    
    if not images or len(images) < 3:
        return jsonify({"success": False, "message": "Please capture at least 3 face images"}), 400
    
    students = load_students()
    
    face_folder = os.path.join(FACES_DIR, reg_no)
    os.makedirs(face_folder, exist_ok=True)
    
    saved = 0
    for i, img_b64 in enumerate(images):
        img = decode_image(img_b64)
        face_roi, _ = detect_face(img)
        if face_roi is not None:
            cv2.imwrite(os.path.join(face_folder, f"face_{i}.jpg"), face_roi)
            saved += 1
    
    if saved < 2:
        return jsonify({"success": False, "message": f"Only {saved} valid face(s) detected. Please retake with better lighting."}), 400
    
    students[reg_no] = {
        "name": name,
        "department": department,
        "reg_no": reg_no,
        "registered_at": datetime.now().isoformat()
    }
    save_students(students)
    
    # Retrain model
    train_model()
    
    return jsonify({"success": True, "message": f"Student '{name}' registered successfully with {saved} face samples!"})

@app.route("/api/mark-attendance", methods=["POST"])
def mark_attendance():
    data = request.json
    reg_no = data.get("reg_no", "").strip().upper()
    image_b64 = data.get("image")
    
    if not reg_no or not image_b64:
        return jsonify({"success": False, "message": "Register number and face image required"}), 400
    
    students = load_students()
    if reg_no not in students:
        return jsonify({"success": False, "message": f"Register number {reg_no} not found in system"}), 404
    
    # Detect face
    img = decode_image(image_b64)
    face_roi, _ = detect_face(img)
    if face_roi is None:
        return jsonify({"success": False, "message": "No face detected. Please look at the camera clearly."}), 400
    
    # Load recognizer and predict
    recognizer, label_map = load_recognizer()
    if recognizer is None:
        return jsonify({"success": False, "message": "Face model not trained yet. Please register students first."}), 500
    
    label, confidence = recognizer.predict(face_roi)
    predicted_reg = label_map.get(label)
    
    # LBPH: lower confidence = better match (0=perfect, ~80=acceptable)
    CONFIDENCE_THRESHOLD = 85
    
    if predicted_reg != reg_no or confidence > CONFIDENCE_THRESHOLD:
        return jsonify({
            "success": False,
            "message": f"Face does not match register number {reg_no}. Confidence: {confidence:.1f}. Please try again."
        }), 401
    
    # Mark attendance
    today_att = get_today_attendance()
    now = datetime.now()
    today_str = date.today().strftime("%Y-%m-%d")
    
    student = students[reg_no]
    
    if reg_no in today_att and today_att[reg_no]["status"] == "Present":
        return jsonify({
            "success": True,
            "already_marked": True,
            "message": f"Attendance already marked for {student['name']} at {today_att[reg_no]['time']}",
            "student": student
        })
    
    today_att[reg_no] = {
        "reg_no": reg_no,
        "name": student["name"],
        "department": student["department"],
        "date": today_str,
        "time": now.strftime("%H:%M:%S"),
        "status": "Present",
        "confidence": round(float(confidence), 2)
    }
    save_today_attendance(today_att)
    
    return jsonify({
        "success": True,
        "message": f"✅ Attendance marked for {student['name']}!",
        "student": student,
        "time": now.strftime("%H:%M:%S"),
        "confidence": round(float(confidence), 2)
    })

@app.route("/api/finalize-day", methods=["POST"])
def finalize_day():
    """Mark all absent students for today."""
    students = load_students()
    today_att = get_today_attendance()
    today_str = date.today().strftime("%Y-%m-%d")
    
    absent_count = 0
    for reg_no, info in students.items():
        if reg_no not in today_att:
            today_att[reg_no] = {
                "reg_no": reg_no,
                "name": info["name"],
                "department": info["department"],
                "date": today_str,
                "time": "--:--:--",
                "status": "Absent",
                "confidence": None
            }
            absent_count += 1
    
    save_today_attendance(today_att)
    present_count = sum(1 for v in today_att.values() if v["status"] == "Present")
    
    return jsonify({
        "success": True,
        "message": f"Day finalized! Present: {present_count}, Absent: {absent_count}",
        "present": present_count,
        "absent": absent_count
    })

@app.route("/api/attendance/today", methods=["GET"])
def today_attendance():
    students = load_students()
    today_att = get_today_attendance()
    today_str = date.today().strftime("%Y-%m-%d")
    
    records = []
    for reg_no, info in students.items():
        if reg_no in today_att:
            records.append(today_att[reg_no])
        else:
            records.append({
                "reg_no": reg_no,
                "name": info["name"],
                "department": info["department"],
                "date": today_str,
                "time": "--",
                "status": "Not Marked",
                "confidence": None
            })
    
    present = sum(1 for r in records if r["status"] == "Present")
    absent = sum(1 for r in records if r["status"] == "Absent")
    not_marked = sum(1 for r in records if r["status"] == "Not Marked")
    
    return jsonify({
        "records": records,
        "summary": {"present": present, "absent": absent, "not_marked": not_marked, "total": len(records)}
    })

@app.route("/api/attendance/history", methods=["GET"])
def attendance_history():
    records = []
    for fname in sorted(os.listdir(ATTENDANCE_DIR), reverse=True):
        if fname.endswith(".json"):
            fpath = os.path.join(ATTENDANCE_DIR, fname)
            with open(fpath, "r") as f:
                day_data = json.load(f)
            date_str = fname.replace(".json", "")
            present = sum(1 for v in day_data.values() if v["status"] == "Present")
            absent = sum(1 for v in day_data.values() if v["status"] == "Absent")
            records.append({"date": date_str, "present": present, "absent": absent, "total": len(day_data)})
    return jsonify(records)

@app.route("/api/students", methods=["GET"])
def get_students():
    return jsonify(list(load_students().values()))

@app.route("/api/detect-face", methods=["POST"])
def detect_face_api():
    """Quick face detection check for live preview."""
    data = request.json
    image_b64 = data.get("image")
    img = decode_image(image_b64)
    face_roi, bbox = detect_face(img)
    return jsonify({"detected": face_roi is not None, "bbox": bbox})

@app.route("/api/export-csv", methods=["GET"])
def export_csv():
    date_str = request.args.get("date", date.today().strftime("%Y-%m-%d"))
    att_file = os.path.join(ATTENDANCE_DIR, f"{date_str}.json")
    if not os.path.exists(att_file):
        return jsonify({"error": "No attendance found for this date"}), 404
    with open(att_file, "r") as f:
        data = json.load(f)
    df = pd.DataFrame(list(data.values()))
    csv_path = os.path.join(ATTENDANCE_DIR, f"{date_str}_attendance.csv")
    df.to_csv(csv_path, index=False)
    return send_from_directory(ATTENDANCE_DIR, f"{date_str}_attendance.csv", as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
