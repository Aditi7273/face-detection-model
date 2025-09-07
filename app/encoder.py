# app/encoder.py
import numpy as np
import torch
from typing import Optional
from utils.image_utils import preprocess_face

# -------------------------------
# Optional imports (fail gracefully)
# -------------------------------
try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("Warning: InsightFace not available. InsightFace encoding will be disabled.")

try:
    from facenet_pytorch import InceptionResnetV1
    FACENET_AVAILABLE = True
except ImportError:
    FACENET_AVAILABLE = False
    print("Warning: facenet-pytorch not available. FaceNet encoding will be disabled.")

# -------------------------------
# Global model instances
# -------------------------------
_insightface_app = None
_facenet_model = None
_device = None

# -------------------------------
# Initialization functions
# -------------------------------
def _initialize_insightface():
    """Initialize InsightFace model (primary)."""
    global _insightface_app
    if not INSIGHTFACE_AVAILABLE:
        return False
    
    try:
        print("[ENCODER] Initializing InsightFace embedding model...")
        _insightface_app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        _insightface_app.prepare(ctx_id=0, det_size=(160, 160))
        print("[ENCODER] InsightFace embedding model ready.")
        return True
    except Exception as e:
        print(f"[ENCODER] Failed to initialize InsightFace: {e}")
        return False


def _initialize_facenet():
    """Initialize FaceNet model (fallback)."""
    global _facenet_model, _device
    if not FACENET_AVAILABLE:
        return False
    
    try:
        print("[ENCODER] Initializing FaceNet embedding model...")
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _facenet_model = InceptionResnetV1(pretrained="vggface2").eval().to(_device)
        print(f"[ENCODER] FaceNet embedding model ready on {_device}.")
        return True
    except Exception as e:
        print(f"[ENCODER] Failed to initialize FaceNet: {e}")
        return False


def _get_available_models():
    """Get list of available models."""
    models = []
    if INSIGHTFACE_AVAILABLE and _insightface_app is not None:
        models.append("insightface")
    if FACENET_AVAILABLE and _facenet_model is not None:
        models.append("facenet")
    return models

# -------------------------------
# Initialize models on import
# -------------------------------
_insightface_ready = _initialize_insightface()
_facenet_ready = _initialize_facenet()

# -------------------------------
# Embedding extractors
# -------------------------------
def get_face_embedding_insightface(face_or_img) -> Optional[np.ndarray]:
    """
    Extract embedding using InsightFace.
    Input: face object (InsightFace) OR NumPy preprocessed image.
    Output: L2-normalized 512D vector.
    """
    if not _insightface_ready or _insightface_app is None:
        return None
    
    emb = None

    # Case A: Already an InsightFace face object
    if hasattr(face_or_img, "embedding"):
        emb = face_or_img.embedding.astype("float32")

    # Case B: Raw image (apply preprocessing first)
    elif isinstance(face_or_img, np.ndarray):
        processed = preprocess_face(face_or_img)
        faces = _insightface_app.get(processed)
        if len(faces) > 0:
            emb = faces[0].embedding.astype("float32")

    if emb is None:
        return None

    # Normalize
    norm = np.linalg.norm(emb)
    return emb if norm == 0 else emb / norm


def get_face_embedding_facenet(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Extract embedding using FaceNet.
    Input: NumPy preprocessed image.
    Output: L2-normalized 512D vector.
    """
    if not _facenet_ready or _facenet_model is None:
        return None
    
    try:
        face = preprocess_face(image)
        face_tensor = torch.tensor(face / 255.0, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(_device)

        with torch.no_grad():
            embedding = _facenet_model(face_tensor).cpu().numpy().flatten()

        norm = np.linalg.norm(embedding)
        return embedding if norm == 0 else embedding / norm

    except Exception as e:
        print(f"[ENCODER] FaceNet embedding failed: {e}")
        return None

# -------------------------------
# Universal API
# -------------------------------
def get_embedding(image: np.ndarray, model: str = "auto") -> Optional[np.ndarray]:
    """
    Universal embedding extractor.
    Args:
        image: NumPy image
        model: 'auto', 'insightface', or 'facenet'
    """
    if model == "insightface":
        return get_face_embedding_insightface(image)
    elif model == "facenet":
        return get_face_embedding_facenet(image)
    elif model == "auto":
        if _insightface_ready:
            result = get_face_embedding_insightface(image)
            if result is not None:
                return result
        if _facenet_ready:
            result = get_face_embedding_facenet(image)
            if result is not None:
                return result
        print("[ENCODER] No embedding models available")
        return None
    else:
        raise ValueError(f"Unknown model: {model}")


def get_face_embedding(face_or_img, model: str = "auto") -> Optional[np.ndarray]:
    """
    Main entrypoint. Handles both face objects and raw images.
    """
    if hasattr(face_or_img, "embedding"):
        return get_face_embedding_insightface(face_or_img)
    elif isinstance(face_or_img, np.ndarray):
        return get_embedding(face_or_img, model)
    else:
        print(f"[ENCODER] Unsupported input type: {type(face_or_img)}")
        return None


def get_model_info() -> dict:
    """Return model availability info."""
    return {
        "insightface_available": _insightface_ready,
        "facenet_available": _facenet_ready,
        "available_models": _get_available_models(),
        "device": _device if _facenet_ready else "CPU",
    }

# -------------------------------
# Embedding comparison
# -------------------------------
def compare_embeddings(emb1: np.ndarray, emb2: np.ndarray, metric: str = "cosine") -> float:
    """
    Compare two embeddings with cosine or euclidean.
    """
    if metric == "cosine":
        return float(np.dot(emb1, emb2))  # normalized vectors
    elif metric == "euclidean":
        return float(np.linalg.norm(emb1 - emb2))
    elif metric == "dot":
        return float(np.dot(emb1, emb2))
    else:
        raise ValueError(f"Unknown metric: {metric}")

# -------------------------------
# Legacy aliases (safe fallback)
# -------------------------------
def get_embedding_legacy(image: np.ndarray) -> np.ndarray:
    result = get_face_embedding_facenet(image)
    return result if result is not None else np.zeros(512)

def get_face_embedding_legacy(face_or_img):
    return get_face_embedding_insightface(face_or_img)
