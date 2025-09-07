# utils/image_utils.py
import cv2
import numpy as np
from skimage import exposure
from typing import Optional, Dict, Tuple, Union, Any, List
from PIL import Image

# Optional imports - handle gracefully if not available
try:
    from facenet_pytorch import MTCNN
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False
    print("Warning: facenet_pytorch not available. MTCNN alignment will be disabled.")

# Initialize MTCNN if available
if MTCNN_AVAILABLE:
    mtcnn = MTCNN(keep_all=False, device='cpu')


# -----------------------------
# ALIGNMENT HELPERS
# -----------------------------
def _eye_centers_from_insightface(face) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """
    Extract eye centers from an InsightFace face object.
    face.kps typically has 5 points: [left_eye, right_eye, nose, left_mouth, right_mouth]
    """
    if not hasattr(face, "kps") or face.kps is None or len(face.kps) < 2:
        return None
    left, right = face.kps[0], face.kps[1]
    return (int(left[0]), int(left[1])), (int(right[0]), int(right[1]))


def align_face_basic(image: np.ndarray, landmarks: Union[List, Tuple]) -> np.ndarray:
    """Basic alignment using two eye points."""
    if len(landmarks) != 2:
        return image
    left_eye, right_eye = landmarks
    dy, dx = right_eye[1] - left_eye[1], right_eye[0] - left_eye[0]
    angle = np.degrees(np.arctan2(dy, dx))

    eyes_center = ((left_eye[0] + right_eye[0]) // 2,
                   (left_eye[1] + right_eye[1]) // 2)

    M = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC)


def align_face_mtcnn(image: np.ndarray) -> np.ndarray:
    """Align face using MTCNN keypoints (eyes)."""
    if not MTCNN_AVAILABLE:
        print("Warning: MTCNN not available, returning original image")
        return image
    try:
        img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        boxes, probs, landmarks = mtcnn.detect(img, landmarks=True)
        if boxes is None or landmarks is None:
            return image
        pts = landmarks[0]  # take first face
        left_eye, right_eye = pts[0], pts[1]

        dx, dy = right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]
        angle = np.degrees(np.arctan2(dy, dx))
        eyes_center = ((left_eye[0] + right_eye[0]) / 2,
                       (left_eye[1] + right_eye[1]) / 2)

        rot_mat = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
        return cv2.warpAffine(image, rot_mat, (image.shape[1], image.shape[0]))
    except Exception as e:
        print(f"MTCNN alignment failed: {e}")
        return image


def align_face(image: np.ndarray, landmarks: Optional[Any] = None, method: str = 'auto') -> np.ndarray:
    """
    Universal alignment.
    - If InsightFace face object with kps → use basic align
    - Else fallback to MTCNN
    """
    if method == 'mtcnn' or (landmarks is None and method == 'auto'):
        return align_face_mtcnn(image)
    if hasattr(landmarks, "kps"):  # InsightFace face object
        eyes = _eye_centers_from_insightface(landmarks)
        if eyes: return align_face_basic(image, eyes)
    if isinstance(landmarks, (list, tuple)) and len(landmarks) == 2:
        return align_face_basic(image, landmarks)
    return image


# -----------------------------
# QUALITY + NORMALIZATION
# -----------------------------
def rgb_normalize(img: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance normalization per channel."""
    x = img.astype(np.float32)
    for c in range(3):
        channel = x[..., c]
        m, s = channel.mean(), channel.std() + 1e-6
        x[..., c] = (channel - m) / s
    return x


def _apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


def variance_of_laplacian(gray: np.ndarray) -> float:
    """Blur metric via Laplacian variance."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_with_padding(img: np.ndarray, bbox: Tuple[int, int, int, int], pad_ratio: float = 0.15) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = (x2 - x1), (y2 - y1)
    px, py = int(bw * pad_ratio), int(bh * pad_ratio)
    x1p, y1p = max(0, x1 - px), max(0, y1 - py)
    x2p, y2p = min(w, x2 + px), min(h, y2 + py)
    return img[y1p:y2p, x1p:x2p]


def basic_occlusion_check(landmarks: Any) -> bool:
    """
    Heuristic occlusion check:
    - If InsightFace face object has no kps, mark occluded.
    """
    if hasattr(landmarks, "kps") and landmarks.kps is not None:
        return False
    return True


# -----------------------------
# PREPROCESSING PIPELINES
# -----------------------------
def preprocess_face_simple(face_img: np.ndarray, target_size: Tuple[int, int] = (160, 160)) -> np.ndarray:
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # Ensure uint8 before equalizeHist
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    eq = cv2.equalizeHist(gray)
    eq_color = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
    return cv2.resize(eq_color, target_size)


def preprocess_face_advanced(
    image: np.ndarray,
    landmarks: Optional[Any] = None,
    target_size: Tuple[int, int] = (160, 160),
    use_skimage: bool = False
) -> np.ndarray:
    aligned = align_face(image, landmarks)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)

    # Ensure uint8 before histogram equalization
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if use_skimage:
        equalized = (exposure.equalize_hist(gray) * 255).astype(np.uint8)
    else:
        equalized = cv2.equalizeHist(gray)

    resized = cv2.resize(equalized, target_size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)


def preprocess_face_pipeline(
    img_bgr: np.ndarray,
    landmarks: Optional[Any] = None,
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
    target_size: Tuple[int, int] = (160, 160),
    use_rgb: bool = True,
    lowlight_gray_fallback: bool = True,
    lowlight_threshold: float = 60,
    clahe_clip: float = 2.0,
    clahe_grid: Tuple[int, int] = (8, 8),
    pad_ratio: float = 0.15,
    quality_cfg: Optional[Dict] = None,
    alignment_method: str = 'auto'
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if quality_cfg is None:
        quality_cfg = {
            'min_face_size': 80,
            'min_brightness': 35,
            'max_brightness': 220,
            'blur_var_threshold': 80.0
        }

    face = crop_with_padding(img_bgr, bbox_xyxy, pad_ratio) if bbox_xyxy is not None else img_bgr.copy()
    face_aligned = align_face(face, landmarks, method=alignment_method)

    gray = cv2.cvtColor(face_aligned, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    blur_var = variance_of_laplacian(gray)
    h, w = face_aligned.shape[:2]

    quality = {
        'brightness': brightness,
        'blur_var': blur_var,
        'size_ok': min(h, w) >= quality_cfg['min_face_size'],
        'brightness_ok': (quality_cfg['min_brightness'] <= brightness <= quality_cfg['max_brightness']),
        'blur_ok': blur_var >= quality_cfg['blur_var_threshold'],
        'occluded': basic_occlusion_check(landmarks)
    }

    if use_rgb:
        face_rgb = cv2.cvtColor(face_aligned, cv2.COLOR_BGR2RGB)
        if lowlight_gray_fallback and brightness < lowlight_threshold:
            g = _apply_clahe(gray, clahe_clip, clahe_grid)
            face_proc = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        else:
            face_proc = face_rgb
        face_proc = cv2.resize(face_proc, target_size, interpolation=cv2.INTER_AREA)
        face_proc = rgb_normalize(face_proc)
    else:
        g = _apply_clahe(gray, clahe_clip, clahe_grid)
        face_proc = cv2.resize(g, target_size, interpolation=cv2.INTER_AREA)
        face_proc = cv2.cvtColor(face_proc, cv2.COLOR_GRAY2RGB)
        face_proc = rgb_normalize(face_proc)

    return face_proc, quality


def preprocess_face(
    image: np.ndarray,
    landmarks: Optional[Any] = None,
    method: str = 'advanced',
    target_size: Tuple[int, int] = (160, 160),
    **kwargs
) -> np.ndarray:
    if method == 'simple':
        return preprocess_face_simple(image, target_size)
    elif method == 'advanced':
        return preprocess_face_advanced(image, landmarks, target_size, **kwargs)
    elif method == 'pipeline':
        result, _ = preprocess_face_pipeline(image, landmarks, target_size=target_size, **kwargs)
        return result
    else:
        raise ValueError(f"Unknown method: {method}. Choose from 'simple', 'advanced', 'pipeline'")
