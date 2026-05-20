"""
Configuration and constants for the Biometric Voting Authentication System
"""

# Camera Settings
CAMERA_ID = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS = 30

# Oval ROI (Region of Interest) Settings
OVAL_WIDTH_RATIO = 0.5  # 50% of frame width
OVAL_HEIGHT_RATIO = 0.65  # 65% of frame height
OVAL_COLOR = (0, 255, 0)  # Green
OVAL_THICKNESS = 3

# Face Alignment Thresholds
NOSE_CENTER_TOLERANCE = 60  # pixels
MIN_FACE_SIZE = 150  # min width/height in pixels
MAX_FACE_SIZE = 500  # max width/height in pixels
MAX_HEAD_TILT_DEGREES = 15  # maximum rotation angle
STABILITY_REQUIRED_FRAMES = 30  # frames to consider face stable (~1 second at 30 FPS)

# Liveness Detection Settings
EYE_ASPECT_RATIO_THRESHOLD = 0.2  # EAR threshold for blink detection
REQUIRED_BLINKS = 1  # minimum blinks needed to confirm liveness
MOVEMENT_THRESHOLD = 10  # pixels of movement tolerance

# Lighting Check Settings
MIN_BRIGHTNESS = 60   # minimum mean grayscale value (0-255) — Feature 1
MAX_BRIGHTNESS = 220  # maximum mean grayscale value (0-255) — Feature 1

# Face Embedding Settings
EMBEDDING_DIM = 512
EMBEDDING_CONFIDENCE_THRESHOLD = 0.5

# Milvus / Zilliz Connection Settings
MILVUS_ALIAS = "default"
MILVUS_COLLECTION_NAME = "biometric_voters"
COLLECTION_METRIC_TYPE = "COSINE"

# IMPORTANT: Update these with your Zilliz Cloud credentials
MILVUS_URI = "https://in01-0ca5a70ec56ac65.gcp-us-west1.vectordb.zillizcloud.com:443"
MILVUS_TOKEN = "a9761ae01739984e610ab8285289e16ffc34c4c82e33429ca91c69a94723266da04235064eb599eb8b782e49cd0d094b1b65357c"

# Voter Authentication Thresholds (kept for legacy test_components.py)
DUPLICATE_SIMILARITY_THRESHOLD = 0.28
SIMILARITY_METRIC_TYPE = "COSINE"

# UI Display Settings
FONT = "Arial"
TEXT_COLOR = (255, 255, 255)  # White
ERROR_COLOR = (0, 0, 255)  # Red
SUCCESS_COLOR = (0, 255, 0)  # Green
WARNING_COLOR = (0, 255, 255)  # Yellow
FONT_SCALE = 0.7
FONT_THICKNESS = 2

# ArcFace / Embedding Model Settings
ARCFACE_MODEL_NAME = "ArcFace"     # DeepFace model name
DEVICE = "cpu"                     # or "cuda" if GPU available

# ── YOLOv8 Face Detection ──────────────────────────────────────────────────
YOLO_MODEL_PATH     = "yolov8n-face.pt"  # auto-downloaded by ultralytics
YOLO_CONF_THRESHOLD = 0.50               # minimum detection confidence
YOLO_IOU_THRESHOLD  = 0.45              # NMS IOU threshold
ALIGNED_FACE_SIZE   = 112               # ArcFace standard input (112 or 224)

# ── Voter Matching Thresholds ──────────────────────────────────────────────
# For COSINE metric in Zilliz: score = 1 means identical, 0 means orthogonal
# Threshold between 0.5 and 0.6 is ideal for DeepFace ArcFace.
VOTE_SIMILARITY_THRESHOLD    = 0.55     # min score to recognise voter
DUPLICATE_VOTE_THRESHOLD     = 0.55     # same value used for duplicate check

# Logging
LOG_LEVEL = "INFO"
ENABLE_DEBUG_LOGS = True
