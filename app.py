import cv2
import mediapipe as mp
import numpy as np
import os
import time
from ultralytics import YOLO

MODEL_PATH = "yolov8n.pt"  
CONF_THRESHOLD = 0.5
SNAPSHOT_DIR = "snapshots"

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# INIT YOLO + MEDIAPIPE

print(" Loading YOLO model:", MODEL_PATH)
model = YOLO(MODEL_PATH)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=3,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# CAMERA SETUP

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print(" Camera not found.")
    exit()

print(" Detection started... (Press 'q' to quit manually)")

alert_triggered = False
snapshot_path = None
alert_reason = None
last_face_count = None  

# MAIN LOOP

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not captured properly.")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 1️ FACE CHECK (Mediapipe)

    results = face_mesh.process(rgb)
    faces = results.multi_face_landmarks
    face_count = len(faces) if faces else 0

    # Print only when count changes
    if face_count != last_face_count:
        if face_count == 0:
            print("No face detected ")
        else:
            print(f"Faces detected: {face_count}")
        last_face_count = face_count

    if face_count > 1 and not alert_triggered:
        alert_triggered = True
        alert_reason = "Multiple faces detected"
        timestamp = int(time.time())
        snapshot_path = os.path.join(SNAPSHOT_DIR, f"multiface_{timestamp}.jpg")
        cv2.imwrite(snapshot_path, frame)
        print(f" {alert_reason}! Snapshot saved: {snapshot_path}")
        break


    #  GADGET DETECTION (YOLO)
    results_yolo = model(frame, stream=False, verbose=False)
    boxes = results_yolo[0].boxes

    for box in boxes:
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = model.names[cls].lower()

        if label in ["cell phone", "laptop", "tv", "keyboard", "remote", "mouse"]:
            if conf > CONF_THRESHOLD and not alert_triggered:
                alert_triggered = True
                alert_reason = f"Gadget detected ({label})"
                timestamp = int(time.time())
                snapshot_path = os.path.join(SNAPSHOT_DIR, f"gadget_{timestamp}.jpg")
                cv2.imwrite(snapshot_path, frame)
                print(f" {alert_reason}! Snapshot saved: {snapshot_path}")
                break

    if alert_triggered:
        break


    # SHOW CLEAN CAMERA FEED

    cv2.imshow("Clean Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# CLEANUP
cap.release()
cv2.destroyAllWindows()

if not alert_triggered:
    print("Session ended normally. No gadget or multiple face detected.")
