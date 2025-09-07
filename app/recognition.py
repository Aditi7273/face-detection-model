from app.detection import detect_faces

def recognize_face(image, db_embeddings):
    faces = detect_faces(image)
    if not faces:
        return None

    # Take the first detected face
    face = faces[0]
    embedding = face.embedding

    # Compare with your dataset
    best_match = None
    best_score = float("inf")

    for person_name, person_embedding in db_embeddings.items():
        score = np.linalg.norm(embedding - person_embedding)
        if score < best_score:
            best_score = score
            best_match = person_name

    return best_match, best_score
