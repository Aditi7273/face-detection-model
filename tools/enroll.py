import argparse
import os
import glob
import cv2
import numpy as np
import face_recognition
import yaml
from utils.image_utils import preprocess_face_pipeline
from app.encoder import Encoder
from utils.path_utils import ensure_dir

with open("configs/model_config.yaml", "r") as f:
    CFG = yaml.safe_load(f)

PRE, QUAL = CFG['preprocessing'], CFG['quality']

AUG_BRIGHTNESS = [0.75, 1.0, 1.25]
AUG_BLUR = [0, 3]    # Gaussian kernel size (0 = no blur, 3 = mild)
AUG_ROT = [-8, 0, 8]

def apply_augs(img):
    imgs = []
    for a in AUG_BRIGHTNESS:
        tmp = np.clip(img * a, -3.0, 3.0)  # since normalized, keep range sane
        imgs.append(tmp.astype(np.float32))
    augd = []
    for im in imgs:
        # convert back to uint8 RGB for rotation/blur then renormalize
        u = ((im - im.min()) / (im.max() - im.min() + 1e-6) * 255).astype(np.uint8)
        for r in AUG_ROT:
            h, w = u.shape[:2]
            M = cv2.getRotationMatrix2D((w//2, h//2), r, 1.0)
            rot = cv2.warpAffine(u, M, (w, h), flags=cv2.INTER_CUBIC)
            for b in AUG_BLUR:
                if b > 0:
                    rotb = cv2.GaussianBlur(rot, (b, b), 0)
                else:
                    rotb = rot
                # renormalize
                augd.append(_renorm(rotb))
    return augd

def _renorm(u8_rgb):
    x = u8_rgb.astype(np.float32)
    for c in range(3):
        m, s = x[..., c].mean(), x[..., c].std() + 1e-6
        x[..., c] = (x[..., c] - m) / s
    return x

def enroll_folder(images_dir, person_id, out_dir, save_multiple=True):
    encoder = Encoder()
    ensure_dir(out_dir)
    embeddings = []

    for p in glob.glob(os.path.join(images_dir, "*.jpg")) + glob.glob(os.path.join(images_dir, "*.png")):
        img_bgr = cv2.imread(p)
        if img_bgr is None:
            continue

        boxes = face_recognition.face_locations(img_bgr[:, :, ::-1], model="hog")
        if not boxes:
            continue
        landmarks_all = face_recognition.face_landmarks(img_bgr[:, :, ::-1])

        # pick largest face if multiple
        areas = [(b[2]-b[0])*(b[1]-b[3]) for b in boxes]
        idx = int(np.argmax(areas))
        box = boxes[idx]
        lm = landmarks_all[idx] if idx < len(landmarks_all) else {}

        x1y1x2y2 = (box[3], box[0], box[1], box[2])

        img_proc, q = preprocess_face_pipeline(
            img_bgr, lm, x1y1x2y2,
            target_size=tuple(PRE['target_size']),
            use_rgb=PRE['use_rgb'],
            lowlight_gray_fallback=PRE['lowlight_gray_fallback'],
            lowlight_threshold=PRE['lowlight_threshold'],
            clahe_clip=PRE['clahe_clip_limit'],
            clahe_grid=tuple(PRE['clahe_tile_grid']),
            pad_ratio=PRE['pad_ratio'],
            quality_cfg=QUAL
        )
        if not (q['size_ok'] and q['blur_ok'] and q['brightness_ok']):
            continue

        emb = encoder.get_embedding(img_proc)
        embeddings.append(emb)

        # augment
        for aug in apply_augs(img_proc.copy()):
            emb_a = encoder.get_embedding(aug)
            embeddings.append(emb_a)

    if not embeddings:
        print(f"[WARN] No usable images for {person_id}")
        return

    embs = np.stack(embeddings, axis=0).astype(np.float32)

    if save_multiple:
        # Save all embeddings for this person
        out_path = os.path.join(out_dir, f"{person_id}.npy")
        np.save(out_path, embs)
    else:
        # Save centroid
        centroid = embs.mean(axis=0, keepdims=True)
        out_path = os.path.join(out_dir, f"{person_id}.npy")
        np.save(out_path, centroid)

    print(f"[OK] Enrolled {person_id}: {embs.shape} -> {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--person_id", required=True, help="Suspect/person identifier (folder name)")
    parser.add_argument("--images_dir", required=True, help="Folder with that person's images")
    parser.add_argument("--out_dir", default="data/embeddings")
    parser.add_argument("--save_multiple", action="store_true", help="Store multiple vectors per person")
    args = parser.parse_args()

    enroll_folder(args.images_dir, args.person_id, args.out_dir, save_multiple=args.save_multiple)
