# tools/diagnose_embeddings.py
import os, sys
import numpy as np
import cv2
from PIL import Image
import pickle
import faiss
from insightface.app import FaceAnalysis

# ==== CONFIG ====
PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
KNOWN_DIR = os.path.join(PROJECT_ROOT, "app", "known_faces")
EMBED_DIR = os.path.join(PROJECT_ROOT, "app", "embeddings")
INDEX_PATH = os.path.join(EMBED_DIR, "face_index.faiss")
LABELS_PATH = os.path.join(EMBED_DIR, "labels.pkl")  # update if you use labels.npy
# =================

def l2(a, b):
    return np.linalg.norm(a - b)

def cosine(a, b):
    a2 = a / np.linalg.norm(a)
    b2 = b / np.linalg.norm(b)
    return float(np.dot(a2, b2))

def load_labels():
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "rb") as f:
            return pickle.load(f)
    # fallback: try numpy
    np_path = os.path.join(EMBED_DIR, "labels.npy")
    if os.path.exists(np_path):
        return list(np.load(np_path, allow_pickle=True))
    raise FileNotFoundError("Labels file not found.")

def load_index():
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError("FAISS index file not found at: " + INDEX_PATH)
    index = faiss.read_index(INDEX_PATH)
    return index

def find_sample_image():
    # pick first identity and first image for deterministic test
    for person in os.listdir(KNOWN_DIR):
        pdir = os.path.join(KNOWN_DIR, person)
        if os.path.isdir(pdir):
            for f in os.listdir(pdir):
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    return person, os.path.join(pdir, f)
    raise FileNotFoundError("No known face images found in app/known_faces")

def get_embedding_from_pil(app, img_path):
    img = Image.open(img_path).convert("RGB")
    img_np = np.asarray(img)
    faces = app.get(img_np)
    if not faces:
        return None
    return faces[0].embedding

def get_embedding_from_cv2(app, img_path):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    faces = app.get(img_rgb)
    if not faces:
        return None
    return faces[0].embedding

def main():
    print("[DIAG] Initializing model...")
    app = FaceAnalysis(name='buffalo_l')
    app.prepare(ctx_id=0)
    print("[DIAG] Model ready.")

    person, img_path = find_sample_image()
    print("[DIAG] Testing image:", img_path, "for identity:", person)

    emb_pil = get_embedding_from_pil(app, img_path)
    emb_cv2 = get_embedding_from_cv2(app, img_path)

    if emb_pil is None:
        print("[ERROR] Model failed to detect face (PIL path).")
        sys.exit(1)
    if emb_cv2 is None:
        print("[ERROR] Model failed to detect face (CV2 path).")
        sys.exit(1)

    print(f"[DIAG] Embedding shapes: pil={emb_pil.shape}, cv2={emb_cv2.shape}")
    print(f"[DIAG] L2(pil, cv2) = {l2(emb_pil, emb_cv2):.6f}")
    print(f"[DIAG] Cosine(pil, cv2) = {cosine(emb_pil, emb_cv2):.6f}")

    # Compare with stored embeddings if exists
    # try embeddings.npy or embeddings.npz
    emb_file_npy = os.path.join(EMBED_DIR, "embeddings.npy")
    if os.path.exists(emb_file_npy):
        stored_embeddings = np.load(emb_file_npy, allow_pickle=True)
        # if stored_embeddings is array-of-arrays, find matching label
        labels = load_labels()
        # Find index for this person
        try:
            idx = labels.index(person)
            stored_emb = stored_embeddings[idx].astype("float32")
            print(f"[DIAG] L2(pil, stored) = {l2(emb_pil, stored_emb):.6f}")
            print(f"[DIAG] Cosine(pil, stored) = {cosine(emb_pil, stored_emb):.6f}")
        except ValueError:
            print("[WARN] Person not found in labels list.")
    else:
        print("[DIAG] No embeddings.npy found to compare stored embedding.")

    # FAISS index integrity check
    try:
        index = load_index()
        print("[DIAG] FAISS index loaded. ntotal =", index.ntotal)
        labels = load_labels()
        print("[DIAG] labels count =", len(labels))
        if index.ntotal != len(labels):
            print("[WARN] Number of vectors in index != number of labels")
    except Exception as e:
        print("[ERROR] FAISS/labels load failed:", e)

    # Query FAISS with the PIL embedding to see top-3 results
    try:
        embq = emb_pil.reshape(1, -1).astype("float32")
        # If index was built for L2, search returns distances; for IP index distances are similarity
        D, I = index.search(embq, 5)
        print("[DIAG] FAISS top-5 indices:", I[0])
        print("[DIAG] FAISS top-5 distances:", D[0])
        # show labels for indices (if labels available)
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, "rb") as f:
                lab = pickle.load(f)
            print("[DIAG] FAISS top-5 labels:", [lab[i] if i < len(lab) else "?" for i in I[0]])
    except Exception as e:
        print("[ERROR] FAISS search failed:", e)

if __name__ == "__main__":
    main()
