# train_model.py (improved)
import cv2
import numpy as np
from sklearn.decomposition import PCA
import torch
import os
import pickle

print(f"CUDA available: {torch.cuda.is_available()}")

# ----------------------
# 0. Augmentation function
# ----------------------
def augment_face(img, num_aug=10):
    """Generate augmented faces from one input grayscale face image."""
    h, w = img.shape[:2]
    augmented = []

    for _ in range(num_aug):
        aug = img.copy()

        # random brightness / contrast
        alpha = 0.8 + 0.4*np.random.rand()   # contrast
        beta = np.random.randint(-30, 30)    # brightness
        aug = cv2.convertScaleAbs(aug, alpha=alpha, beta=beta)

        # random rotation
        angle = np.random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        aug = cv2.warpAffine(aug, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # random blur
        if np.random.rand() > 0.5:
            k = np.random.choice([3, 5])
            aug = cv2.GaussianBlur(aug, (k, k), 0)

        # random Gaussian noise
        if np.random.rand() > 0.5:
            noise = np.random.normal(0, 10, (h, w)).astype(np.int16)
            aug = np.clip(aug.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        augmented.append(aug)

    return augmented


# ----------------------
# 1) Load dataset images
# ----------------------
sample_paths = []
directory_path = r"C:\Users\usEr\Desktop\ALL_Project\Linear_face_recognition_blur\dataset_faces"
image_extensions = ('.jpg', '.jpeg', '.png', '.gif', '.bmp')

try:
    if not os.path.isdir(directory_path):
        print(f"❌ Error: Directory not found at {directory_path}")
    else:
        for filename in os.listdir(directory_path):
            if filename.lower().endswith(image_extensions):
                full_path = os.path.join(directory_path, filename)
                sample_paths.append(full_path)
                print(f"📸 Found image file: {full_path}")
    
    if not sample_paths:
        raise ValueError("No face images found in dataset folder!")

except Exception as e:
    print(f"An error occurred while finding images: {e}")
    exit()

patch_vectors = []

# ----------------------
# 2) Preprocess + Augment
# ----------------------
for p in sample_paths:
    img = cv2.imread(p)
    if img is None:
        raise RuntimeError(f"❌ Image not found: {p}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # normalize lighting

    crop = cv2.resize(gray, (128, 128))
    patch_vectors.append(crop.flatten().astype(np.float32))

    # Add augmentations
    for aug in augment_face(crop, num_aug=20):
        patch_vectors.append(cv2.resize(aug, (128, 128)).flatten().astype(np.float32))

# ----------------------
# 3) Train PCA
# ----------------------
X = np.stack(patch_vectors)
print(f"🟢 Training PCA with {X.shape[0]} samples.")

n_components = min(30, X.shape[0])  # allow richer subspace
pca = PCA(n_components=n_components)
pca.fit(X)

# Save *all* reference PCA embeddings (not just mean)
ref_pca_coords = pca.transform(X)

# ----------------------
# 4) Save model
# ----------------------
model_data = {
    "pca_model": pca,
    "ref_pca_coords": ref_pca_coords
}

with open("face_recognition_model.pkl", "wb") as f:
    pickle.dump(model_data, f)

print("✅ Model trained and saved successfully as face_recognition_model.pkl!")
