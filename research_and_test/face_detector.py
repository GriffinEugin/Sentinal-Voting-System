"""
face_detector.py
YOLOv8-based face detector for Sentinel-Vote Biometric Voting System.

Replaces MediaPipe face detection with YOLOv8-face for:
  - Higher detection accuracy at angles, glasses, partial occlusion
  - 5-point facial landmark keypoints for geometric alignment
  - Clean 112x112 or 224x224 aligned face crops for ArcFace embedding

On first run, ultralytics will auto-download yolov8n-face.pt (~6 MB).
"""

import cv2
import numpy as np
import logging
import os
import urllib.request
from pathlib import Path
from typing import Optional, Tuple, List

logger = logging.getLogger(__name__)

# The yolov8n-face.pt model is a community model.
# Primary source: deepinsight/insightface-style re-exports via GitHub releases.
# We mirror it from the most stable public release URL.
_FACE_MODEL_URL = (
    "https://github.com/akanametov/yolov8-face/releases/download/v0.0.0/yolov8n-face.pt"
)


class FaceDetector:
    """
    YOLOv8-face based face detector with alignment support.

    Usage:
        detector = FaceDetector()
        detections = detector.detect(frame)          # list of dicts
        aligned  = detector.align_face(frame, det)   # 112x112 BGR crop
    """

    # 5-point reference landmarks (ArcFace standard 112x112 space)
    REFERENCE_LANDMARKS_112 = np.array([
        [38.2946, 51.6963],   # Left eye
        [73.5318, 51.5014],   # Right eye
        [56.0252, 71.7366],   # Nose tip
        [41.5493, 92.3655],   # Left mouth corner
        [70.7299, 92.2041],   # Right mouth corner
    ], dtype=np.float32)

    # 5-point reference landmarks scaled to 224x224
    REFERENCE_LANDMARKS_224 = REFERENCE_LANDMARKS_112 * (224 / 112)

    def __init__(
        self,
        model_path: str = "yolov8n-face.pt",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        aligned_size: int = 112,
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.aligned_size = aligned_size  # 112 or 224
        self.model = None
        self._load_model(model_path)

    def _load_model(self, model_path: str):
        """Load YOLOv8 face model, auto-downloading if required."""
        try:
            from ultralytics import YOLO

            resolved = self._resolve_model(model_path)
            logger.info(f"Loading YOLOv8 face model: {resolved}")
            self.model = YOLO(resolved)
            logger.info("✅ YOLOv8 face model loaded successfully")
        except ImportError:
            logger.error("ultralytics not installed. Run: pip install ultralytics")
            raise
        except Exception as e:
            logger.error(f"Failed to load YOLOv8 model: {e}")
            raise

    @staticmethod
    def _resolve_model(model_path: str) -> str:
        """
        Return a valid model path:
        1. If the file already exists locally, use it as-is.
        2. If it's the face model name, try to download it from GitHub.
        3. If download fails, fall back to yolov8n.pt (generic detection).
        """
        p = Path(model_path)
        if p.exists():
            return str(p)

        if "face" in model_path.lower():
            try:
                dest = Path(model_path)
                logger.info(f"Downloading yolov8-face model from {_FACE_MODEL_URL} …")
                urllib.request.urlretrieve(_FACE_MODEL_URL, dest)
                logger.info(f"✅ Downloaded to {dest}")
                return str(dest)
            except Exception as dl_err:
                logger.warning(
                    f"Could not download {model_path} ({dl_err}). "
                    "Falling back to generic yolov8n.pt (standard face detection)."
                )
                return "yolov8n.pt"   # ultralytics auto-downloads this

        return model_path   # let ultralytics handle it

    def detect(self, frame: np.ndarray) -> List[dict]:
        """
        Detect faces in a BGR frame.

        Returns a list of dicts, each with:
            - 'box'        : [x1, y1, x2, y2] in pixels
            - 'confidence' : float (0-1)
            - 'keypoints'  : np.ndarray shape (5, 2) or None
        Sorted by confidence descending.
        """
        if self.model is None:
            return []

        try:
            results = self.model.predict(
                source=frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )
        except Exception as e:
            logger.warning(f"YOLOv8 detection error: {e}")
            return []

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            kps_all = result.keypoints  # may be None if model has no kps

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())

                # Extract 5-point keypoints if available
                keypoints = None
                if kps_all is not None and i < len(kps_all.data):
                    kp = kps_all.data[i].cpu().numpy()  # shape: (5, 2) or (5, 3)
                    if kp.shape[1] >= 2:
                        keypoints = kp[:, :2].astype(np.float32)

                detections.append({
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": conf,
                    "keypoints": keypoints,
                })

        # Sort by confidence descending
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def best_detection(self, frame: np.ndarray) -> Optional[dict]:
        """Return the highest-confidence detection, or None."""
        dets = self.detect(frame)
        return dets[0] if dets else None

    def align_face(
        self, frame: np.ndarray, detection: dict
    ) -> Optional[np.ndarray]:
        """
        Produce a geometrically aligned face crop.

        Uses 5-point keypoints when available (best quality).
        Falls back to a simple bbox crop + resize when keypoints are absent.

        Returns:
            BGR numpy array of shape (aligned_size, aligned_size, 3), or None.
        """
        box = detection["box"]
        keypoints = detection.get("keypoints")
        size = self.aligned_size
        ref_lm = (
            self.REFERENCE_LANDMARKS_112
            if size == 112
            else self.REFERENCE_LANDMARKS_224
        )

        # --- Branch A: keypoint-based affine alignment ---
        if keypoints is not None and len(keypoints) == 5:
            try:
                transform = self._estimate_norm(keypoints, size)
                aligned = cv2.warpAffine(frame, transform, (size, size))
                return aligned
            except Exception as e:
                logger.debug(f"Affine alignment failed ({e}); falling back to crop")

        # --- Branch B: bbox crop + resize ---
        return self._crop_and_resize(frame, box, size)

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _estimate_norm(
        landmarks: np.ndarray, size: int
    ) -> np.ndarray:
        """
        Estimate affine transform from 5 source landmarks to the
        ArcFace reference template at (size x size).
        """
        ref = FaceDetector.REFERENCE_LANDMARKS_112.copy()
        if size != 112:
            ref = ref * (size / 112)

        M, _ = cv2.estimateAffinePartial2D(
            landmarks.reshape(-1, 1, 2),
            ref.reshape(-1, 1, 2),
            method=cv2.LMEDS,
        )
        if M is None:
            raise ValueError("Affine estimation returned None")
        return M

    @staticmethod
    def _crop_and_resize(
        frame: np.ndarray, box: List[int], size: int
    ) -> Optional[np.ndarray]:
        """Crop bbox region with 10% padding then resize."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1

        # Add ~10% padding
        pad_x = int(bw * 0.10)
        pad_y = int(bh * 0.10)
        x1p = max(0, x1 - pad_x)
        y1p = max(0, y1 - pad_y)
        x2p = min(w, x2 + pad_x)
        y2p = min(h, y2 + pad_y)

        crop = frame[y1p:y2p, x1p:x2p]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (size, size))

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[dict],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """
        Draw bounding boxes and keypoints on a frame (for debugging/UI).
        Returns a copy of the frame with annotations.
        """
        vis = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            conf = det["confidence"]
            kps = det.get("keypoints")

            # Bounding box
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)

            # Confidence label
            label = f"Face {conf:.2f}"
            cv2.putText(
                vis, label, (x1, max(y1 - 8, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thickness
            )

            # Keypoints
            if kps is not None:
                kp_colors = [
                    (255, 165, 0),   # L eye  – orange
                    (255, 165, 0),   # R eye  – orange
                    (0, 255, 255),   # Nose   – cyan
                    (0, 128, 255),   # L mouth – blue
                    (0, 128, 255),   # R mouth – blue
                ]
                for j, (kx, ky) in enumerate(kps):
                    cv2.circle(vis, (int(kx), int(ky)), 3, kp_colors[j], -1)

        return vis


def validate_single_face(
    detections: List[dict], conf_threshold: float = 0.5
) -> Tuple[bool, str, Optional[dict]]:
    """
    Validate that exactly ONE high-confidence face is present.

    Returns:
        (is_valid, reason_message, detection_or_None)
    """
    high_conf = [d for d in detections if d["confidence"] >= conf_threshold]

    if len(high_conf) == 0:
        return False, "No face detected — please position your face in the oval", None
    if len(high_conf) > 1:
        return False, "Multiple faces detected — only one person allowed at a time", None

    return True, "Face detected", high_conf[0]
