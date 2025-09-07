import argparse, cv2, yaml, face_recognition, numpy as np
from utils.image_utils import preprocess_face_pipeline
from app.encoder import Encoder
from app.match import Matcher

with open("configs/model_config.yaml", "r") as f:
    CFG = yaml.safe_load(f)

PRE, QUAL, MATCH = CFG['preprocessing'], CFG['quality'], CFG['matching']

def verify(image_path):
    img_bgr = cv2.imread(image_path)
    boxes = face_recognition.face_locations(img_bgr[:, :, ::-1], model="hog")
    lms = face_recognition.face_landmarks(img_bgr[:, :, ::-1])

    if not boxes:
        print("No face found.")
        return

    # choose largest
    areas = [(b[2]-b[0])*(b[1]-b[3]) for b in boxes]
    idx = int(np.argmax(areas))
    box = boxes[idx]
    lm = lms[idx] if idx < len(lms) else {}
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
        print(f"Low-quality face: {q}")
        return

    enc = Encoder()
    emb = enc.get_embedding(img_proc)
    from app.match import Matcher
    matcher = Matcher(threshold=MATCH['cosine_threshold'])
    person_id, score = matcher.find_best(emb)
    is_match = score >= MATCH['cosine_threshold']
    print(f"Match: {is_match}, person_id: {person_id}, score: {score:.3f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    verify(args.image)
