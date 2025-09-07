import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

FACE_MODEL_NAME = os.getenv("FACE_MODEL_NAME", "buffalo_l")
BASE_DIR = Path(__file__).resolve().parent
FAISS_INDEX_PATH = str(BASE_DIR / "embeddings" / "faiss_index.bin")
LABELS_PATH = str(BASE_DIR / "embeddings" / "labels.pkl")