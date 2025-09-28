# predict_faces.py
import cv2
import numpy as np
from filterpy.kalman import KalmanFilter
from ultralytics import YOLO
import torch
import os
import pickle

print(f"CUDA available: {torch.cuda.is_available()}")

# ----------------------
# 1) Load the trained PCA model and reference vector
# ----------------------
try:
    with open("face_recognition_model.pkl", "rb") as f:
        model_data = pickle.load(f)
    pca = model_data["pca_model"]
    ref_pca_coords = model_data["ref_pca_coords"]
    print("✅ Model loaded successfully from face_recognition_model.pkl!")
except FileNotFoundError:
    print("Error: 'face_recognition_model.pkl' not found. Please run 'train_model.py' first.")
    exit()


# ----------------------
# 2. Kalman filter for bbox smoothing
# ----------------------
def make_kf():
    kf = KalmanFilter(dim_x=8, dim_z=4)
    dt = 1.0
    kf.F = np.eye(8)
    for i in range(4):
        kf.F[i, i+4] = dt
    kf.H = np.zeros((4, 8))
    kf.H[0,0] = 1; kf.H[1,1] = 1; kf.H[2,2] = 1; kf.H[3,3] = 1
    kf.P *= 10.0
    kf.R *= 5.0
    kf.Q *= 0.01
    return kf
kf = None

# ----------------------
# 3. Utility: cosine similarity
# ----------------------
def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-10))

# ----------------------
# 4. Process video with YOLO
# ----------------------
model = YOLO("yolov8n-face.pt")
cap = cv2.VideoCapture(0)
fps = cap.get(cv2.CAP_PROP_FPS) or 25
out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output_blurred.mp4", fourcc, fps, (out_w, out_h))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4, verbose=False, device="0")

    for r in results:
        for box in r.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box.tolist())
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            crop = cv2.resize(gray_face, (128, 128)).flatten().astype(np.float32)
            coords = pca.transform([crop])[0]
            # Compare against all reference embeddings
            sims = [cosine_sim(coords, ref) for ref in ref_pca_coords]
            sim = max(sims)  # take the best match
            print("sim = ",sim)


            if sim > 0.4:  # Not you → blur
                ksize = (max(1, (x2-x1)//3)|1, max(1, (y2-y1)//3)|1)
                blurred = cv2.GaussianBlur(face_crop, ksize, 0)
                frame[y1:y2, x1:x2] = blurred

    # Show live result
    cv2.imshow("Live Face Blur", frame)

    # Press "q" to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

