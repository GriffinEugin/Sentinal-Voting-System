"""
face_engine.py
Initialises MediaPipe Face Mesh and exposes DeepFace ArcFace embeddings.
"""

import cv2 # type: ignore
import numpy as np # type: ignore
import logging
from typing import Optional

import mediapipe as mp # type: ignore
from mediapipe.python.solutions import face_mesh as mp_face_mesh # type: ignore
from mediapipe.python.solutions import drawing_utils as mp_drawing # type: ignore

from deepface import DeepFace # type: ignore
from config import ARCFACE_MODEL_NAME # type: ignore

logger = logging.getLogger(__name__)

logger.info("Initialising MediaPipe FaceMesh (Detection & UI overlay) ...")
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=2,  # single-person rule enforce
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
logger.info("[SUCCESS] MediaPipe FaceMesh ready")

def process_frame_for_mesh(rgb_frame):
    """Returns the MediaPipe face mesh results."""
    return face_mesh.process(rgb_frame)

def extract_face_crop(clean_frame, face_lm, w: int, h: int) -> np.ndarray:
    """Extracts a padded face crop from the pristine frame using MediaPipe landmarks."""
    x_coords = [int(lm_pt.x * w) for lm_pt in face_lm.landmark]
    y_coords = [int(lm_pt.y * h) for lm_pt in face_lm.landmark]
    x_min, x_max = max(0, min(x_coords)), min(w, max(x_coords))
    y_min, y_max = max(0, min(y_coords)), min(h, max(y_coords))

    pad_x = int((x_max - x_min) * 0.2)
    pad_y = int((y_max - y_min) * 0.2)
    py_min, py_max = max(0, y_min - pad_y), min(h, y_max + pad_y)
    px_min, px_max = max(0, x_min - pad_x), min(w, x_max + pad_x)

    return clean_frame[py_min:py_max, px_min:px_max]

def get_arcface_embedding(face_crop: np.ndarray) -> Optional[np.ndarray]:
    """Generate a 512-D ArcFace embedding securely from the clean face crop."""
    try:
        results = DeepFace.represent(
            img_path=face_crop,
            model_name=ARCFACE_MODEL_NAME,
            enforce_detection=False,
            detector_backend="skip",
            align=True,
        )
        if results:
            emb = np.array(results[0]["embedding"], dtype=np.float32)
            emb /= np.linalg.norm(emb) + 1e-9    # L2 normalise
            return emb
    except Exception as e:
        logger.warning(f"Embedding error: {e}")
    return None
