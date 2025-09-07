# tools/capture_and_recognize.py
import cv2
import os
import pickle
import numpy as np
from datetime import datetime
from app.detection import detect_faces
from app.encoder import get_embedding

# Paths
EMBEDDINGS_FILE = "app/embeddings/embeddings.npy"
LABELS_FILE = "app/embeddings/labels.pkl"
CAPTURE_DIR = "app/static/captures"
DETECTED_DIR = "app/detected"

os.makedirs(CAPTURE_DIR, exist_ok=True)
os.makedirs(DETECTED_DIR, exist_ok=True)

# Load embeddings and labels
embeddings = np.load(EMBEDDINGS_FILE)
with open(LABELS_FILE, "rb") as f:
    labels = pickle.load(f)

# Normalize embeddings (cosine similarity)
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


def match_face(embedding, face_crop, threshold=0.35):
    """
    Match embedding against known embeddings.
    If similarity > threshold → ALERT, else FREE TO GO.
    """
    embedding = embedding / np.linalg.norm(embedding)
    sims = np.dot(embeddings, embedding.T).squeeze()
    idx = np.argmax(sims)
    confidence = sims[idx]
    name = labels[idx]

    if confidence >= threshold:
        # 🚨 Suspect detected → Save cropped image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{name}_{timestamp}.jpg"
        save_path = os.path.join(DETECTED_DIR, filename)
        cv2.imwrite(save_path, face_crop)

        print(f"\n🚨 ALERT! Suspect Identified: {name} | Confidence: {confidence:.2f}")
        print(f"📸 Snapshot saved at: {save_path}\n")
        return name, confidence, "ALERT"
    else:
        print(f"\n✅ FREE TO GO | Confidence: {confidence:.2f}")
        return "Unknown", confidence, "CLEAR"


def recognize_face_from_image(image):
    faces = detect_faces(image)
    if not faces:
        return []

    # Take largest face for recognition
    bbox, face_crop = max(faces, key=lambda x: (x[0][2]-x[0][0])*(x[0][3]-x[0][1]))
    embedding = get_embedding(face_crop)
    name, confidence, status = match_face(embedding, face_crop)

    return [{"name": name, "confidence": confidence, "bbox": bbox, "status": status, "crop": face_crop}]


def main():
    cap = cv2.VideoCapture(0)
    print("[INFO] Press 'c' to capture & recognize face, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        key = cv2.waitKey(1) & 0xFF

        if key == ord('c'):
            results = recognize_face_from_image(frame)
            if results:
                for r in results:
                    x1, y1, x2, y2 = r["bbox"]
                    name, conf, status = r["name"], r["confidence"], r["status"]

                    # Red bbox for ALERT, Green for CLEAR
                    color = (0, 0, 255) if status == "ALERT" else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{name} ({conf:.2f})", (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            else:
                print("[INFO] No faces detected.")

        elif key == ord('q'):
            break

        cv2.imshow("Webcam Feed", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
