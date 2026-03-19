# 👤 Face Detection + Landmarks

> Comparing Haar Cascades vs MediaPipe Face Detection vs MediaPipe Face Mesh on static images — no camera required.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10-orange)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 📌 Problem Statement

Face detection is a foundational computer vision task — but not all detectors are equal. This project compares **three different approaches** to face detection and landmark extraction on the same images, making it easy to see their real-world tradeoffs in accuracy, bounding box quality, and information richness.

**Key question:** When should you use Haar Cascades vs a modern CNN-based detector vs full facial landmark extraction?

---

## 🔍 Approaches Comparison

| Feature | Haar Cascades | MediaPipe Detection | MediaPipe Face Mesh |
|---|---|---|---|
| **Method** | Hand-crafted intensity patterns | BlazeFace CNN | CNN + 3D mesh model |
| **Output** | Bounding box only | Bounding box + confidence | 468 facial landmarks |
| **Color input** | Grayscale | RGB | RGB |
| **Confidence score** | ❌ None | ✅ 0–1 float | ❌ N/A |
| **Chin coverage** | ❌ Often misses | ✅ Tight fit | ✅ Full face |
| **Speed** | ⚡ Very fast | ⚡ Fast | 🐢 Slower |
| **Use case** | Simple detection, low compute | Production detection | AR filters, drowsiness, emotion |

### Why Haar misses the chin
Haar Cascades were designed in 2001 and detect intensity patterns around the **eyes, nose bridge, and forehead** — not the full face. This is why bounding boxes consistently cut off the lower face.

### Why MediaPipe wins on accuracy
MediaPipe uses BlazeFace — a lightweight CNN optimized for mobile/edge deployment. It understands the full face structure, giving tighter and more complete bounding boxes with a confidence score.

### What 468 landmarks unlock
With landmark coordinates for eyes, lips, jawline, and nose, you can build:
- 🚗 **Driver drowsiness detection** — Eye Aspect Ratio (EAR) from eye landmarks
- 🎓 **Exam monitoring** — detect if a person is talking using Mouth Aspect Ratio (MAR)
- 📱 **AR filters** — Snapchat/Instagram style overlays anchored to facial structure
- 🎭 **Emotion detection** — classify expressions from landmark geometry

---

## 🛠️ Tech Stack

- **Python 3.12**
- **OpenCV 4.13** — image I/O, Haar detection, drawing
- **MediaPipe 0.10** — BlazeFace detection + Face Mesh landmarks
- **GitHub Codespaces** — cloud development, no local setup needed

---

## ⚙️ How To Run

### 1. Clone the repo
```bash
git clone https://github.com/samy1406/face-detection-landmarks.git
cd face-detection-landmarks
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download MediaPipe models
```bash
mkdir models
wget -O models/detector.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
wget -O models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

### 4. Add test images
```bash
mkdir images output
wget -O images/face1.jpg https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/biden.jpg
wget -O images/face2.jpg https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama.jpg
```

### 5. Run the scripts
```bash
# Individual approaches
python3 src/haar_face_detection.py
python3 src/mediapipe_face_detection.py
python3 src/mediapipe_face_mesh.py

# Side-by-side comparison
python3 src/compare_approaches.py
```

Output images are saved to the `output/` folder.

---

## 📊 Results

### Side-by-side comparison — same image, three approaches

![Comparison](output/merged.jpg)

| Haar (blue) | MediaPipe Detection (green) | Face Mesh (dots) |
|---|---|---|
| Fast, misses chin | Tight box, 0.86 confidence | 468 landmarks mapped |

---

## 💡 What I Learned

**1. Color format matters more than you think**
OpenCV reads images as BGR. MediaPipe expects RGB. Passing BGR data labeled as RGB causes silent color channel errors — always convert explicitly with `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)`.

**2. Normalized vs pixel coordinates**
MediaPipe Face Mesh returns landmark coordinates as fractions between 0 and 1. Converting to pixels requires multiplying `.x` by image width and `.y` by image height — the same pattern used in YOLO bounding boxes.

**3. Haar Cascades are not broken — just limited**
Haar works well for fast, frontal-face detection with minimal compute. For production systems with varied lighting, angles, or where you need confidence scores, MediaPipe is the clear winner.

**4. 468 landmarks unlock real products**
A bounding box tells you where a face is. Landmarks tell you the structure of that face — enabling drowsiness detection, AR filters, emotion classification, and lip-sync analysis. The jump from detection to landmarks is the jump from "is there a face?" to "what is this face doing?"

---

## 📁 Project Structure

```
face-detection-landmarks/
├── src/
│   ├── haar_face_detection.py        # OpenCV Haar Cascade approach
│   ├── mediapipe_face_detection.py   # MediaPipe BlazeFace detection
│   ├── mediapipe_face_mesh.py        # 468 facial landmarks
│   └── compare_approaches.py         # Side-by-side comparison
├── images/                           # Input test images
├── models/                           # MediaPipe .tflite model files
├── output/                           # Generated output images
├── requirements.txt
└── README.md
```

---

## 🔗 Links

- 📺 YouTube walkthrough: *coming soon*
- 👤 GitHub: [@samy1406](https://github.com/samy1406)
- 📄 MediaPipe Face Detection docs: https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector