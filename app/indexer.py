# app/indexer.py
import os
import numpy as np
import faiss
import pickle

EMBEDDINGS_DIR = "app/embeddings"
INDEX_FILE = "app/faiss_index.bin"
LABELS_FILE = "app/faiss_labels.pkl"

embeddings = []
labels = []

for file in os.listdir(EMBEDDINGS_DIR):
    if file.endswith(".npy"):
        label = file.replace(".npy", "")
        data = np.load(os.path.join(EMBEDDINGS_DIR, file))
        for emb in data:
            embeddings.append(emb)
            labels.append(label)

if not embeddings:
    print("[ERROR] No embeddings found. Run encoder.py first.")
    exit()

embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Save index and labels
faiss.write_index(index, INDEX_FILE)
with open(LABELS_FILE, "wb") as f:
    pickle.dump(labels, f)

print(f"[INFO] Indexed {len(labels)} embeddings from {len(set(labels))} people.")
