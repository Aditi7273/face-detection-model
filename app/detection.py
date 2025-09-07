import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Initialize InsightFace CNN detector
app = FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

# Minimum face size (pixels) to consider valid
MIN_FACE_SIZE = 40  

def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """Convert float or other dtype image to uint8 [0-255]."""
    if img is None or img.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    if img.dtype == np.uint8:
        return img
    x = (img - img.min()) / (img.max() - img.min() + 1e-6)
    return (x * 255).clip(0, 255).astype(np.uint8)

def _enhance_crop(img: np.ndarray) -> np.ndarray:
    """
    Preprocess crop: grayscale, histogram equalization, back to BGR
    """
    img = _to_uint8_rgb(img)
    if img.ndim != 3 or img.shape[2] != 3:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)
    return cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)

def detect_faces(frame: np.ndarray):
    """
    Detect faces using InsightFace CNN and return (bbox, preprocessed_crop)
    Skips bad detections gracefully.
    """
    faces = app.get(frame)
    h, w = frame.shape[:2]
    results = []

    for face in faces:
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox

        # Clamp to frame boundaries
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        # Skip invalid or too small detections
        if x2 <= x1 or y2 <= y1:
            continue
        if (x2 - x1) < MIN_FACE_SIZE or (y2 - y1) < MIN_FACE_SIZE:
            continue

        crop = frame[y1:y2, x1:x2]
        if crop is None or crop.size == 0:
            continue

        crop_enh = _enhance_crop(crop)
        results.append((bbox, crop_enh))
    return results

if __name__ == "__main__":
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Error: Could not open camera.")
        exit(1)

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        detections = detect_faces(frame)

        # Draw results
        for bbox, _ in detections:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.imshow("Face Detection (CNN)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
