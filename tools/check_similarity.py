# tools/check_similarity.py
import os, sys, cv2, numpy as np
from insightface.app import FaceAnalysis
from app.match import search_face
from app.encoder import get_face_embedding

ROOT = os.path.dirname(os.path.dirname(__file__))
KNOWN_DIR = os.path.join(ROOT, "app", "known_faces")

print("[CHECK] Loading model...")
app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0)
print("[CHECK] Model ready.")

# pick a sample known image (first person, first image)
person = None
img_path = None
for p in sorted(os.listdir(KNOWN_DIR)):
    pdir = os.path.join(KNOWN_DIR, p)
    if not os.path.isdir(pdir):
        continue
    for f in sorted(os.listdir(pdir)):
        if f.lower().endswith((".jpg", ".png", ".jpeg")):
            person = p
            img_path = os.path.join(pdir, f)
            break
    if person:
        break

if not person:
    print("[CHECK] No images in known_faces. Populate app/known_faces first.")
    sys.exit(1)

print(f"[CHECK] Using stored image: {img_path} for person: {person}")
img = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
faces = app.get(img_rgb)
if not faces:
    print("[CHECK] No face found in stored image.")
    sys.exit(1)
stored_emb = get_face_embedding(faces[0])

# ask user to press 'c' to capture a live photo to compare
print("[CHECK] Capturing one frame from webcam. Press 'c' to capture, 'q' to quit.")
cap = cv2.VideoCapture(0)
while True:
    ret, frame = cap.read()
    if not ret:
        print("[CHECK] can't read camera")
        break
    cv2.imshow("Press 'c' to capture live face", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('c'):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces_live = app.get(frame_rgb)
        if not faces_live:
            print("[CHECK] No face detected in live capture")
            continue
        live_emb = get_face_embedding(faces_live[0])
        # compute cosine similarity
        cos = np.dot(stored_emb, live_emb) / (np.linalg.norm(stored_emb) * np.linalg.norm(live_emb))
        print(f"[CHECK] Cosine similarity stored_vs_live = {cos:.4f}")
        # also query FAISS for live emb
        print("[CHECK] FAISS top matches for live capture:", search_face(live_emb, top_k=5))
        break
    elif k == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
