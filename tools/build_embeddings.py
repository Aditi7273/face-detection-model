# tools/build_index.py
import os
import cv2
import numpy as np
import pickle
import faiss
from typing import List, Tuple, Optional
from insightface.app import FaceAnalysis

# -------------------------------
# Paths
# -------------------------------
ROOT = os.path.dirname(os.path.dirname(__file__))
KNOWN_DIR = os.path.join(ROOT, "app", "known_faces")
EMBED_DIR = os.path.join(ROOT, "app", "embeddings")
INDEX_PATH = os.path.join(EMBED_DIR, "faces.index")
LABELS_PATH = os.path.join(EMBED_DIR, "labels.pkl")
EMBS_NPY = os.path.join(EMBED_DIR, "embeddings.npy")

os.makedirs(EMBED_DIR, exist_ok=True)

# -------------------------------
# Face preprocessing utility functions
# -------------------------------
def preprocess_face(img_rgb: np.ndarray, landmarks: np.ndarray) -> Optional[np.ndarray]:
    """
    Preprocess face with alignment and enhancement.
    
    Args:
        img_rgb: Input image in RGB format
        landmarks: 106-point facial landmarks
    
    Returns:
        Preprocessed and aligned face image, or None if processing fails
    """
    try:
        # Define reference points for alignment (based on eye positions)
        # Using typical eye landmark indices for InsightFace 106-point model
        left_eye_idx = [33, 34, 35, 36, 37, 38]  # Left eye region
        right_eye_idx = [42, 43, 44, 45, 46, 47]  # Right eye region
        
        # Calculate eye centers
        left_eye_center = np.mean(landmarks[left_eye_idx], axis=0)
        right_eye_center = np.mean(landmarks[right_eye_idx], axis=0)
        
        # Calculate angle for rotation
        eye_vector = right_eye_center - left_eye_center
        angle = np.arctan2(eye_vector[1], eye_vector[0]) * 180.0 / np.pi
        
        # Calculate center point between eyes
        eye_center = (left_eye_center + right_eye_center) / 2.0
        
        # Define target face size and eye positions
        face_size = 224
        target_left_eye = (face_size * 0.35, face_size * 0.35)
        target_right_eye = (face_size * 0.65, face_size * 0.35)
        
        # Calculate scale
        current_eye_distance = np.linalg.norm(right_eye_center - left_eye_center)
        target_eye_distance = target_right_eye[0] - target_left_eye[0]
        scale = target_eye_distance / current_eye_distance
        
        # Create transformation matrix
        M = cv2.getRotationMatrix2D(tuple(eye_center), angle, scale)
        
        # Adjust translation to center the face
        target_center = (face_size * 0.5, face_size * 0.4)
        M[0, 2] += target_center[0] - eye_center[0]
        M[1, 2] += target_center[1] - eye_center[1]
        
        # Apply transformation
        aligned = cv2.warpAffine(img_rgb, M, (face_size, face_size), 
                                flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REFLECT)
        
        # Enhance image quality
        aligned = enhance_face_image(aligned)
        
        return aligned
        
    except Exception as e:
        print(f"[BUILD] Face preprocessing failed: {e}")
        return None

def enhance_face_image(img: np.ndarray) -> np.ndarray:
    """
    Enhance face image quality with histogram equalization and denoising.
    
    Args:
        img: Input face image
    
    Returns:
        Enhanced face image
    """
    try:
        # Convert to LAB color space for better color preservation
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels and convert back to RGB
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        # Apply bilateral filter for noise reduction while preserving edges
        enhanced = cv2.bilateralFilter(enhanced, 9, 75, 75)
        
        return enhanced
        
    except Exception as e:
        print(f"[BUILD] Image enhancement failed: {e}")
        return img  # Return original if enhancement fails

# -------------------------------
# Init InsightFace
# -------------------------------
print("[BUILD] Loading InsightFace (ArcFace) models...")
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0)
print("[BUILD] Model ready.")

# -------------------------------
# Embedding computation
# -------------------------------
def compute_embedding_from_path(img_path: str) -> Optional[np.ndarray]:
    """
    Compute face embedding from image path with preprocessing.
    
    Args:
        img_path: Path to the image file
    
    Returns:
        Normalized face embedding or None if no face found
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"[BUILD] ERROR: Could not read {img_path}")
        return None
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    faces = app.get(img_rgb)
    
    if not faces:
        return None
    
    # Get the largest face (most confident detection)
    face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])  # width * height
    
    # Try preprocessing if landmarks are available
    aligned = None
    if hasattr(face, 'kps') and face.kps is not None:
        # Use 5-point landmarks if available
        aligned = align_face_5point(img_rgb, face.kps)
    elif hasattr(face, 'landmark_2d_106') and face.landmark_2d_106 is not None:
        # Use 106-point landmarks if available
        aligned = preprocess_face(img_rgb, face.landmark_2d_106)
    
    # Compute embedding from aligned face if preprocessing succeeded
    if aligned is not None:
        faces_aligned = app.get(aligned)
        if faces_aligned:
            emb = faces_aligned[0].embedding.astype('float32')
            return emb / np.linalg.norm(emb)  # normalize
    
    # Fallback to original face detection embedding
    emb = face.embedding.astype('float32')
    return emb / np.linalg.norm(emb)  # normalize

def align_face_5point(img_rgb: np.ndarray, landmarks: np.ndarray) -> Optional[np.ndarray]:
    """
    Align face using 5-point landmarks (simpler alignment).
    
    Args:
        img_rgb: Input image in RGB format
        landmarks: 5-point facial landmarks
    
    Returns:
        Aligned face image or None if alignment fails
    """
    try:
        # Reference 5-point landmarks for a 224x224 face
        reference = np.array([
            [38.2946, 51.6963],    # left eye
            [73.5318, 51.5014],    # right eye
            [56.0252, 71.7366],    # nose tip
            [41.5493, 92.3655],    # left mouth corner
            [70.7299, 92.2041]     # right mouth corner
        ], dtype=np.float32) * (224 / 112)  # Scale to 224x224
        
        # Compute similarity transform
        tform = cv2.estimateAffinePartial2D(landmarks, reference)[0]
        
        if tform is None:
            return None
            
        # Apply transformation
        aligned = cv2.warpAffine(img_rgb, tform, (224, 224), 
                                flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REFLECT)
        
        return enhance_face_image(aligned)
        
    except Exception as e:
        print(f"[BUILD] 5-point alignment failed: {e}")
        return None

# -------------------------------
# Build index
# -------------------------------
labels = []
embs = []

print(f"[BUILD] Scanning directory: {KNOWN_DIR}")

# Iterate persons (folders)
for person in sorted(os.listdir(KNOWN_DIR)):
    pdir = os.path.join(KNOWN_DIR, person)
    if not os.path.isdir(pdir):
        continue
    
    print(f"[BUILD] Processing person: {person}")
    person_embs = []
    
    for fname in sorted(os.listdir(pdir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff")):
            continue
        
        ppath = os.path.join(pdir, fname)
        emb = compute_embedding_from_path(ppath)
        
        if emb is None:
            print(f"[BUILD] WARNING: no face found in {ppath}, skipping image")
            continue
        
        person_embs.append(emb)
        print(f"[BUILD] ✓ Processed {fname}")

    if not person_embs:
        print(f"[BUILD] WARNING: no valid images for {person}, skipping identity")
        continue

    # Average embeddings for the person to get one robust vector
    avg_emb = np.mean(np.vstack(person_embs), axis=0)
    
    # Normalize to unit length (important for cosine / inner product search)
    avg_emb = avg_emb / np.linalg.norm(avg_emb)

    embs.append(avg_emb.astype('float32'))
    labels.append(person)
    print(f"[BUILD] ✓ Added {person} (images used: {len(person_embs)})")

if len(embs) == 0:
    raise SystemExit("[BUILD] No embeddings found. Populate app/known_faces with subfolders per person.")

# Final embedding matrix
emb_matrix = np.vstack(embs).astype('float32')

# Ensure normalized (faiss.normalize_L2 is safe to call again)
faiss.normalize_L2(emb_matrix)

# Build FAISS index for inner product (cosine when vectors are normalized)
dim = emb_matrix.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(emb_matrix)

# Save outputs
faiss.write_index(index, INDEX_PATH)

with open(LABELS_PATH, "wb") as f:
    pickle.dump(labels, f)

np.save(EMBS_NPY, emb_matrix)

print(f"[BUILD] ✓ Built index at {INDEX_PATH} with {index.ntotal} vectors")
print(f"[BUILD] ✓ Saved labels at {LABELS_PATH}")
print(f"[BUILD] ✓ Saved embeddings at {EMBS_NPY}")
print(f"[BUILD] Index building completed successfully!")

# Verify the built index
print(f"[BUILD] Index verification:")
print(f"  - Embedding dimension: {dim}")
print(f"  - Number of identities: {len(labels)}")
print(f"  - Labels: {labels}")