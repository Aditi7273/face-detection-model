import cv2
import os
import json
import time
import numpy as np
from datetime import datetime
from PIL import Image
from mtcnn import MTCNN
import insightface

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAPTURE_DIR = os.path.join(BASE_DIR, "static", "captures")
os.makedirs(CAPTURE_DIR, exist_ok=True)

# ----------------------------
# Face Detection + Embedding
# ----------------------------
detector = MTCNN()
model = insightface.app.FaceAnalysis(providers=['CPUExecutionProvider'])
model.prepare(ctx_id=0)

print("[ENCODER] InsightFace embedding model ready.")

# ----------------------------
# Helper Functions
# ----------------------------
def align_face_mtcnn(image):
    """Align face using MTCNN. Fallback if it fails."""
    try:
        results = detector.detect_faces(image)
        if len(results) == 0:
            print("[ALIGN] No face detected for alignment.")
            return None
        x, y, w, h = results[0]['box']
        x, y = max(0, x), max(0, y)
        aligned = image[y:y+h, x:x+w]
        return aligned
    except Exception as e:
        print(f"[ALIGN ERROR] {e}")
        return None


def get_embedding(image):
    """Generate embedding using InsightFace."""
    faces = model.get(image)
    if len(faces) == 0:
        print("[ENCODER] No face found.")
        return None
    return faces[0].normed_embedding.tolist()


def save_capture(frame, embedding):
    """Save captured frame and metadata."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    img_path = os.path.join(CAPTURE_DIR, f"capture_{timestamp}.jpg")
    json_path = os.path.join(CAPTURE_DIR, f"capture_{timestamp}.json")

    cv2.imwrite(img_path, frame)

    metadata = {
        "timestamp": timestamp,
        "path": img_path,
        "embedding": embedding
    }

    with open(json_path, "w") as f:
        json.dump(metadata, f)

    print(f"[SAVED] {img_path}")
    print(f"[SAVED] {json_path}")


# ----------------------------
# Webcam Loop
# ----------------------------
def run_capture():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot access webcam.")
        return

    print("[INFO] Preview running. Press SPACE to capture, R to refresh, Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Frame not captured.")
            break

        cv2.imshow("Face Capture", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(" "):  # SPACE = capture
            print("[ACTION] Capture requested.")
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Try alignment
            aligned = align_face_mtcnn(rgb_frame)
            if aligned is not None:
                face_img = aligned
            else:
                print("[ALIGN] Using original frame (no alignment).")
                face_img = rgb_frame

            # Get embedding
            embedding = get_embedding(face_img)
            if embedding is not None:
                save_capture(frame, embedding)

        elif key == ord("r"):  # Refresh
            print("[ACTION] Refresh requested. Clearing screen.")
            continue

        elif key == ord("q"):  # Quit
            print("[EXIT] Quitting preview.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_capture()
