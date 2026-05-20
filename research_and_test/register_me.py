"""
register_me.py  —  Sentinel-Vote
Register a new voter by capturing their face using the webcam.

Uses YOLOv8 for face detection and ArcFace for embedding to match
the updated biometric voting system architecture.
"""

import os
import cv2
import numpy as np
import logging
import uuid
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

from deepface import DeepFace
from pymilvus import MilvusClient
from face_detector import FaceDetector, validate_single_face
from config import (
    MILVUS_URI, MILVUS_TOKEN, MILVUS_COLLECTION_NAME,
    YOLO_MODEL_PATH, YOLO_CONF_THRESHOLD, YOLO_IOU_THRESHOLD,
    ALIGNED_FACE_SIZE, ARCFACE_MODEL_NAME, REGISTER_DUPLICATE_THRESHOLD
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    print("\n" + "="*50)
    print(" VOTER REGISTRATION ".center(50))
    print("="*50)
    
    voter_name = input("Enter Voter Name: ").strip()
    if not voter_name:
        print("❌ Name cannot be empty.")
        return
        
    voter_id = input("Enter Voter ID (leave blank to auto-generate): ").strip()
    if not voter_id:
        voter_id = f"voter_{str(uuid.uuid4())[:8]}"

    # Init Models
    logger.info("Initializing YOLOv8 face detector...")
    detector = FaceDetector(
        model_path=YOLO_MODEL_PATH,
        conf_threshold=YOLO_CONF_THRESHOLD,
        iou_threshold=YOLO_IOU_THRESHOLD,
        aligned_size=ALIGNED_FACE_SIZE,
    )
    
    logger.info("Connecting to Zilliz Vector DB...")
    client = MilvusClient(uri=MILVUS_URI, token=MILVUS_TOKEN)

    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("❌ Webcam not found!")
        return

    print("\n📸 Look at the camera.")
    print("Press 'S' to Save/Register your face.")
    print("Press 'Q' to Quit without saving.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        
        # UI overlays
        cv2.ellipse(frame, (w//2, h//2), (150, 200), 0, 0, 360, (255, 255, 0), 2)
        cv2.putText(frame, "Press 'S' to Capture Face", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Detect face
        detections = detector.detect(frame)
        is_valid, msg, best_det = validate_single_face(detections, conf_threshold=YOLO_CONF_THRESHOLD)

        if is_valid and best_det:
            # Draw box over valid face
            frame = detector.draw_detections(frame, [best_det], color=(0, 255, 0))
        else:
            cv2.putText(frame, msg, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.imshow("Register Voter", frame)

        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s') or key == ord('S'):
            if not is_valid or not best_det:
                logger.warning(f"Registration failed: {msg}")
                continue
                
            logger.info("Aligning face and extracting ArcFace embedding...")
            aligned = detector.align_face(frame, best_det)
            if aligned is None:
                logger.error("Face alignment failed.")
                continue
                
            # Note: the first time this runs, DeepFace will download arcface_weights.h5
            print("\n⏳ Generating embedding... (Note: this may download ArcFace weights on the first run)\n")
            try:
                results = DeepFace.represent(
                    img_path=aligned,
                    model_name=ARCFACE_MODEL_NAME,
                    enforce_detection=False,
                    detector_backend="skip"
                )
                emb = np.array(results[0]["embedding"], dtype=np.float32)
                emb /= np.linalg.norm(emb) + 1e-9  # L2 normalize
            except Exception as e:
                logger.error(f"Failed to generate ArcFace embedding: {e}")
                continue

            # Check if person is already registered
            logger.info("Checking for duplicates in database...")
            try:
                dup_results = client.search(
                    collection_name=MILVUS_COLLECTION_NAME,
                    data=[emb.tolist()],
                    limit=1,
                    output_fields=["voter_name"]
                )
                if dup_results and dup_results[0]:
                    hit = dup_results[0][0]
                    similarity = 1 - hit.get("distance", 1.0)
                    if similarity >= REGISTER_DUPLICATE_THRESHOLD:
                        existing_name = hit["entity"].get("voter_name", "Unknown")
                        logger.error(f"❌ Face already registered to '{existing_name}' (Similarity: {similarity:.2f})")
                        continue
            except Exception as e:
                logger.error(f"Database search failed: {e}")
                continue

            # Insert new record
            logger.info(f"Saving voter '{voter_name}' to database...")
            try:
                res = client.insert(
                    collection_name=MILVUS_COLLECTION_NAME,
                    data=[{
                        "voter_id": voter_id,
                        "voter_name": voter_name,
                        "embedding": emb.tolist(),
                        "has_voted": False,
                        "registered_at": datetime.utcnow().isoformat()
                    }]
                )
                logger.info(f"✅ Success! Voter '{voter_name}' registered. You can now close this window.")
                print("\n🎉 REGISTRATION SUCCESSFUL! 🎉")
                break
            except Exception as e:
                logger.error(f"Failed to save to database: {e}")

        elif key == ord('q') or key == ord('Q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()