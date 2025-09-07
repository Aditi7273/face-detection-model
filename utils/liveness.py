import numpy as np
from typing import Dict, List


def eye_aspect_ratio(eye_pts: List[List[int]]) -> float:
    """
    Compute the Eye Aspect Ratio (EAR) given eye landmarks.
    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

    Args:
        eye_pts: List of 6 or more (x, y) coordinates for the eye contour.

    Returns:
        float: Eye aspect ratio (lower values indicate closed eyes).
    """
    pts = np.array(eye_pts, dtype=np.float32)

    # If fewer than 6 points, approximate by sampling
    if len(pts) < 6:
        idx = np.linspace(0, len(pts) - 1, 6).astype(int)
        pts = pts[idx]

    # Assign points
    p1, p2, p3, p4, p5, p6 = pts[0], pts[1], pts[2], pts[3], pts[4], pts[5]

    # EAR formula
    A = np.linalg.norm(p2 - p6)
    B = np.linalg.norm(p3 - p5)
    C = np.linalg.norm(p1 - p4)

    ear = (A + B) / (2.0 * C + 1e-6)  # avoid divide-by-zero
    return float(ear)


class BlinkLiveness:
    """
    Blink-based liveness detection using Eye Aspect Ratio (EAR).
    """

    def __init__(self, ear_threshold: float = 0.21, consec_frames: int = 3):
        """
        Args:
            ear_threshold (float): Threshold below which eye is considered 'closed'.
            consec_frames (int): Number of consecutive frames EAR must be below threshold to count as blink.
        """
        self.ear_threshold = ear_threshold
        self.consec_frames = consec_frames
        self.counter = 0
        self.total_blinks = 0

    def update(self, landmarks: Dict[str, List[List[int]]]) -> bool:
        """
        Update blink detection based on new landmarks.

        Args:
            landmarks: Dictionary containing 'left_eye' and 'right_eye' as lists of (x, y) points.

        Returns:
            bool: True if at least one blink detected (indicating liveness).
        """
        if 'left_eye' not in landmarks or 'right_eye' not in landmarks:
            return False  # Landmarks missing

        # Compute EAR for both eyes
        left_ear = eye_aspect_ratio(landmarks['left_eye'])
        right_ear = eye_aspect_ratio(landmarks['right_eye'])
        ear = (left_ear + right_ear) / 2.0

        # Check if eyes are closed
        if ear < self.ear_threshold:
            self.counter += 1
        else:
            if self.counter >= self.consec_frames:
                self.total_blinks += 1
            self.counter = 0

        # Liveness check: at least one blink observed
        return self.total_blinks > 0
