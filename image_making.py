import cv2
import os
from ultralytics import YOLO

# Load YOLO face model (you can use yolov8n.pt or a custom face model)
model = YOLO("yolov8n-face.pt")

# Input video of your face turning in different angles
video_path = r"C:\Users\usEr\Desktop\ALL_Project\Linear_face_recognition_blur\WIN_20250926_16_53_55_Pro.mp4"
output_dir = "dataset_faces"

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
frame_count = 0
saved_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_count += 1

    # Detect faces
    results = model(frame, conf=0.5, verbose=False)

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])  # class id
            if cls_id != 0:  # keep only "person"
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            face = frame[y1:y2, x1:x2]


            if face.size > 0:
                save_path = os.path.join(output_dir, f"face_{saved_count:05d}.jpg")
                cv2.imwrite(save_path, face)
                saved_count += 1

    # OPTIONAL: save every Nth frame only (to avoid duplicates)
    # if frame_count % 5 != 0:
    #     continue

cap.release()
print(f"✅ Saved {saved_count} face images in {output_dir}")