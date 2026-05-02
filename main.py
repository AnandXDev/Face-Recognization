import cv2
import os
from datetime import datetime
import numpy as np

# ================== LOAD DATASET ==================
path = "dataset"
images = []
names = []

for file in os.listdir(path):
    if file.endswith(('.jpg', '.png', '.jpeg')):
        img_path = f"{path}/{file}"
        img = cv2.imread(img_path)

        if img is None:
            print(f"❌ Error loading: {img_path}")
            continue

        images.append(cv2.resize(img, (200, 200)))
        names.append(os.path.splitext(file)[0].upper())

print(f"✅ Loaded {len(images)} faces")

# ================== ATTENDANCE TRACK ==================
marked_today = set()

def markAttendance(name):
    if name in marked_today or name == "UNKNOWN":
        return

    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    with open("attendance.csv", "a") as f:
        f.write(f"{name},{date},{time}\n")

    marked_today.add(name)
    print(f"✅ Attendance marked: {name}")

# ================== MATCH FUNCTION ==================
def find_match(frame):
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_frame = cv2.resize(gray_frame, (200, 200))

    best_match = "UNKNOWN"
    min_diff = float('inf')

    for img, name in zip(images, names):
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        diff = cv2.absdiff(gray_img, gray_frame)
        score = np.sum(diff)

        if score < min_diff:
            min_diff = score
            best_match = name

    # Threshold tuning
    if min_diff > 5000000:
        return "UNKNOWN", min_diff

    return best_match, min_diff

# ================== FACE DETECTOR ==================
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# ================== CAMERA ==================
cap = cv2.VideoCapture(0)

print("🚀 Attendance System Started... Press ESC to exit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ Camera error")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_crop = frame[y:y+h, x:x+w]

        name, confidence = find_match(face_crop)

        # Mark attendance
        markAttendance(name)

        # UI Design
        color = (0, 255, 0) if name != "UNKNOWN" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{name}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.putText(frame, f"Score: {int(confidence)}",
                    (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Header UI
    cv2.putText(frame, "Face Attendance System",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Attendance System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()