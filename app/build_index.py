import numpy as np
import os
from app.match import build_faiss_index

# Path where embeddings (.npy) are stored
EMBEDDING_DIR = "app/embeddings"

def load_all_embeddings():
    embeddings = []
    labels = []

    # Iterate over all saved embeddings
    for file in os.listdir(EMBEDDING_DIR):
        if file.endswith(".npy"):
            file_path = os.path.join(EMBEDDING_DIR, file)

            try:
                embedding = np.load(file_path)

                # Ensure embedding has shape (1, 512)
                if embedding.ndim == 1:
                    embedding = embedding.reshape(1, -1)

                embeddings.append(embedding)
                labels.append(file.replace(".npy", ""))  # remove extension
            except Exception as e:
                print(f"[!] Failed to load {file}: {e}")

    if not embeddings:
        raise ValueError("No embeddings found in the embeddings directory. Did you run the embedding generator?")

    return np.vstack(embeddings), labels


if __name__ == "__main__":
    embeddings, labels = load_all_embeddings()
    build_faiss_index(embeddings, labels)
    print(f"[+] Built FAISS index with {len(labels)} identities.")
