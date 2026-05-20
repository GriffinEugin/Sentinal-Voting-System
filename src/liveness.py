"""
liveness.py
Calculates Eye Aspect Ratio (EAR) using MediaPipe landmarks for blink-based liveness detection.
"""

import numpy as np # type: ignore

# 6-point set per eye -> [p1, p2, p3, p4, p5, p6]
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]

def get_eye_pts(landmarks, indices: list, img_w: int, img_h: int) -> np.ndarray:
    """Return (x, y) pixel coords for the six given landmark indices."""
    return np.array(
        [(landmarks[i].x * img_w, landmarks[i].y * img_h) for i in indices],
        dtype=np.float32,
    )

def compute_ear(eye_points: np.ndarray) -> float:
    """
    Compute Eye Aspect Ratio from 6 eye-landmark pixel coords.
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    p1, p2, p3, p4, p5, p6 = eye_points
    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    return float((vertical_1 + vertical_2) / (2.0 * horizontal + 1e-6))
