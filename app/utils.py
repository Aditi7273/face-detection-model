import onnxruntime
import numpy as np
import cv2

# Load face detection model (SCRFD)
def load_face_detector():
    import insightface
    from insightface.app import FaceAnalysis
    face_app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    face_app.prepare(ctx_id=0)
    return face_app

# Load ArcFace model for embeddings
class FaceEncoder:
    def __init__(self, model_path='app/model/glintr100.onnx'):
        self.session = onnxruntime.InferenceSession(model_path, providers=['CPUExecutionProvider'])

    def get_embedding(self, face):
        face = face.astype(np.float32)
        face = np.expand_dims(face, axis=0)
        return self.session.run(None, {'input': face})[0][0]

def load_face_encoder():
    return FaceEncoder()

# Resize and normalize face to 112x112
def preprocess_face(face):
    face = cv2.resize(face, (112, 112))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = (face / 127.5) - 1  # Normalize to [-1, 1]
    return face
