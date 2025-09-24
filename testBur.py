# blur_specific_face.py
import cv2
import numpy as np
import face_recognition
from sklearn.decomposition import PCA
from filterpy.kalman import KalmanFilter

# ----------------------
# 1) Build reference embedding & PCA subspace
# ----------------------
sample_paths = ["/Users/mattew/Desktop/coding/TestingBur/ชื่อเรื่อง.png", "/Users/mattew/Desktop/coding/TestingBur/000A5373 copy.JPG"]  # provide 2-3 images
embeddings = []
patch_vectors = []

for p in sample_paths:
    img = face_recognition.load_image_file(p)
    encs = face_recognition.face_encodings(img)
    if len(encs) == 0:
        raise RuntimeError(f"No face found in {p}")
    embeddings.append(encs[0])

    # For PCA: use grayscale aligned crop (simple center crop used here)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    crop = cv2.resize(gray, (64, 64)).flatten().astype(np.float32)
    patch_vectors.append(crop)

embeddings = np.stack(embeddings)            # shape (m, 128) typically
ref_embedding = np.mean(embeddings, axis=0) # centroid in embedding space

# PCA on raw patches (optional, demonstrates linear algebra)
X = np.stack(patch_vectors)                 # shape (m, 64*64)
pca = PCA(n_components=min(3, X.shape[0]))
pca.fit(X)                                  # computes mean and principal components
ref_pca_coords = pca.transform(X).mean(axis=0)

# ----------------------
# 2) Kalman filter for bbox smoothing (8-dim state)
# ----------------------
def make_kf():
    kf = KalmanFilter(dim_x=8, dim_z=4)
    # state: x, y, w, h, vx, vy, vw, vh
    dt = 1.0
    kf.F = np.eye(8)
    for i in range(4):
        kf.F[i, i+4] = dt
    kf.H = np.zeros((4,8))
    kf.H[0,0] = 1; kf.H[1,1] = 1; kf.H[2,2] = 1; kf.H[3,3] = 1
    kf.P *= 10.0
    kf.R *= 5.0
    kf.Q *= 0.01
    return kf

kf = None

# ----------------------
# 3) Video loop: detect faces, compare, blur, track
# ----------------------
def cosine_sim(a,b):
    return float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-10))

cap = cv2.VideoCapture("TestingBur/Movie on 23-9-2568 BE at 16.02.mp4")
fps = cap.get(cv2.CAP_PROP_FPS) or 25
out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output_blurred.mp4", fourcc, fps, (out_w, out_h))

frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # detect faces and encodings
    locations = face_recognition.face_locations(rgb, model="hog")  # or "cnn"
    encs = face_recognition.face_encodings(rgb, locations)

    matched_bbox = None
    for (top, right, bottom, left), enc in zip(locations, encs):
        sim = cosine_sim(enc, ref_embedding)
        # threshold: tune (0.5-0.6 for dlib embeddings typical)
        if sim > 0.55:
            matched_bbox = (left, top, right, bottom)
            break

    # If matched, init/update Kalman filter
    if matched_bbox is not None:
        l,t,r,b = matched_bbox
        w = r - l; h = b - t; cx = l + w/2; cy = t + h/2
        meas = np.array([cx, cy, w, h])
        if kf is None:
            kf = make_kf()
            kf.x[:4] = np.array([cx, cy, w, h]).reshape(-1, 1)   # ✅ fixed
        else:
            kf.predict()
            kf.update(meas.reshape(-1, 1))

        sx, sy, sw, sh = kf.x[:4]
        # convert back to box
        left = int(sx - sw/2); top = int(sy - sh/2)
        right = int(sx + sw/2); bottom = int(sy + sh/2)

        # clamp
        left, top = max(0,left), max(0,top)
        right, bottom = min(out_w-1,right), min(out_h-1,bottom)

        # apply blur
        face_region = frame[top:bottom, left:right]
        if face_region.size != 0:
            ksize = (max(1, (right-left)//3)|1, max(1, (bottom-top)//3)|1) # odd ints
            blurred = cv2.GaussianBlur(face_region, ksize, 0)
            frame[top:bottom, left:right] = blurred

    else:
        # no match detected; allow Kalman predict-only to drift
        if kf is not None:
            kf.predict()
            sx, sy, sw, sh = kf.x[:4]
            left = int(sx - sw/2); top = int(sy - sh/2)
            right = int(sx + sw/2); bottom = int(sy + sh/2)
            # optional: only blur if confidence high; here we skip to avoid false blur

    out.write(frame)
    frame_idx += 1

cap.release()
out.release()
print("Done. Output: output_blurred.mp4")
