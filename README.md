# 👁️ Face Recognition Based Smart Attendance Management System

A full-stack attendance system using **Python + OpenCV + Flask** with a modern web UI.

---

## 🗂️ Project Structure

```
attendance_system/
├── app.py               ← Flask backend (API + face recognition)
├── auto_finalize.py     ← Scheduler: auto-marks absent at end of day
├── requirements.txt     ← Python dependencies
├── templates/
│   └── index.html       ← Web UI (Register / Mark / Dashboard / Students)
├── data/
│   ├── faces/           ← Stored face samples per student
│   ├── attendance/      ← JSON attendance records per day
│   └── students.json    ← Student registry
└── models/
    ├── face_model.yml   ← Trained LBPH face recognizer
    └── face_model.pkl   ← Label map (label_idx → reg_no)
```

---

## ⚙️ Setup

### 1. Install dependencies
```bash
py -3.10 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** `opencv-python` requires `opencv-contrib-python` for the LBPH recognizer:
```bash
pip install opencv-contrib-python
```

### 2. Run the server
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

### 4. (Optional) Auto-mark absent at end of day
```bash
python auto_finalize.py
```

---

## 🚀 Workflow

### Step 1 — Register Student
1. Go to **Register Student** tab
2. Fill in Register No., Name, Department
3. Look at camera → Click **Capture Face** (3–5 times)
4. Click **Register Student**
5. Face model retrains automatically ✅

### Step 2 — Mark Attendance
1. Go to **Mark Attendance** tab
2. Enter your **Register Number**
3. Look at the camera
4. Click **Scan & Mark Attendance**
5. System verifies face matches register number
6. Attendance is saved with timestamp ✅

### Step 3 — End of Day
- Click **Finalize Day** button (or auto_finalize.py runs at 23:59)
- All students who haven't scanned → marked **Absent** ✅

### Step 4 — Dashboard
- View today's Present / Absent / Not Marked counts
- See full attendance table
- View history chart
- Export CSV for reports

---

## 🧠 How Face Recognition Works

| Component | Technology |
|---|---|
| Face Detection | OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) |
| Face Recognition | LBPH (Local Binary Pattern Histogram) Recognizer |
| Storage | Per-student face image folders |
| Training | Retrained on every new registration |
| Matching | Confidence threshold: **≤ 85** (lower = better match) |

---

## 🔐 Security

- Face must match the entered **Register Number** — both must match
- Confidence threshold prevents spoofing with photos
- Attendance can only be marked once per day per student

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/register` | Register new student |
| POST | `/api/mark-attendance` | Mark attendance via face |
| POST | `/api/finalize-day` | Mark all absent |
| GET | `/api/attendance/today` | Today's records |
| GET | `/api/attendance/history` | All history |
| GET | `/api/students` | All registered students |
| GET | `/api/export-csv?date=YYYY-MM-DD` | Download CSV |

---

## 💡 Tips for Better Accuracy

- Register in the same lighting conditions as attendance marking
- Capture samples from slightly different angles
- Ensure face is well-lit and clearly visible
- Minimum 3 samples, 5 recommended
