import numpy as np
from collections import deque

class EmbeddingSmoother:
    def __init__(self, window_size=7, strategy="avg"):
        self.window_size = window_size
        self.strategy = strategy
        self._buf = deque(maxlen=window_size)

    def push(self, emb: np.ndarray):
        self._buf.append(emb)

    def ready(self) -> bool:
        return len(self._buf) > 0

    def get(self) -> np.ndarray:
        if not self.ready():
            return None
        arr = np.stack(self._buf, axis=0)
        if self.strategy == "avg":
            return arr.mean(axis=0)
        return arr[-1]  # fallback
