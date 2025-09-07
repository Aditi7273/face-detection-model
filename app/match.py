# app/match.py
import os
import cv2
import numpy as np
from datetime import datetime

# Folder to save detected suspects
DETECTED_DIR = "app/detected"
os.makedirs(DETECTED_DIR, exist_ok=True)

def save_detected_face(face_img, suspect_name):
    """Save detected suspect face to detected/ folder with timestamp."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{suspect_name}_{timestamp}.jpg"
    filepath = os.path.join(DETECTED_DIR, filename)
    cv2.imwrite(filepath, face_img)
    return filepath

def match_face(embedding, known_embeddings, face_img, threshold=0.35):
    """
    Match face embedding against known embeddings.
    If match > threshold → trigger ALERT and save snapshot.
    Otherwise → mark as 'Unknown' (Free to Go).
    """

    best_name = "Unknown"
    best_conf = 0.0

    for name, known_emb in known_embeddings.items():
        dist = np.linalg.norm(embedding - known_emb)
        confidence = 1 / (1 + dist)  # Convert distance → confidence (0-1)

        if confidence > best_conf:
            best_conf = confidence
            best_name = name

    if best_conf >= threshold:
        # 🚨 Suspect detected
        save_path = save_detected_face(face_img, best_name)
        print(f"\n🚨 ALERT! Suspect Identified: {best_name} | Confidence: {best_conf:.2f}")
        print(f"📸 Snapshot saved at: {save_path}\n")
        return best_name, best_conf, "ALERT"
    else:
        # ✅ Not a suspect
        print(f"\n✅ FREE TO GO | Confidence: {best_conf:.2f}")
        return "Unknown", best_conf, "CLEAR"
