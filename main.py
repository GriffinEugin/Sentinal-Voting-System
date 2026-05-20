"""
main.py  —  Sentinel-Vote
Real-time biometric voting authentication via webcam.

This is the orchestration script linking the Database, AI, UI, and Liveness modules.
"""

import os
import sys

# Windows cp1252 emoji encoding fix
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import cv2
import logging

from config import (
    MIN_BRIGHTNESS, MAX_BRIGHTNESS,
    EYE_ASPECT_RATIO_THRESHOLD, REQUIRED_BLINKS,
    VOTE_SIMILARITY_THRESHOLD
)

from src import (
    setup_collection, search_voter, record_new_voter, check_aadhaar_duplicate,
    get_arcface_embedding, process_frame_for_mesh, extract_face_crop,
    compute_ear, LEFT_EYE_IDX, RIGHT_EYE_IDX, get_eye_pts,
    show_registration_screen, display_already_voted_alert, draw_oval_guide, 
    draw_face_mesh, draw_status_overlay
)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/biometric_voting.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ── Voting Pipeline Helper ────────────────────────────────────────────────────
def _run_vote_pipeline(face_crop, voter_full_name, voter_aadhaar):
    """Executes embedding and checks uniqueness in Zilliz."""
    logger.info("[INFO] Generating ArcFace embedding from clean crop ...")
    embedding = get_arcface_embedding(face_crop)
    if embedding is None:
        return "[ERROR] Embedding failed - try again", (0, 0, 255), False

    results = search_voter(embedding)
    
    # Force this specific retrieval logic:
    if results and len(results) > 0 and len(results[0]) > 0:
        best_match = results[0][0]
        if best_match.distance > 0.45:
            # Pull the name directly from the DB record
            db_identity = best_match.entity.get("voter_name")
            return f"ALREADY VOTED: {db_identity}", (0, 0, 255), False

    # Since they are not in the DB, they must register now
    logger.info("[INFO] No matching face found. Prompting Registration.")
    voter_full_name, voter_aadhaar = show_registration_screen()
    if not voter_full_name:
        return "[WARNING] Registration Cancelled", (0, 200, 255), False

    # Aadhaar Pre-Check
    aadhaar_results = check_aadhaar_duplicate(voter_aadhaar)
    if len(aadhaar_results) > 0:
        matched_name = aadhaar_results[0].get("voter_name", "Unknown")
        masked = "XXXX XXXX " + aadhaar_results[0].get("voter_aadhaar", "000000000000")[-4:]
        logger.warning(f"[WARNING] Pre-check failed: {matched_name} already voted.")
        display_already_voted_alert(matched_name, masked)
        return f"AADHAAR DUPLICATE: {matched_name}", (0, 0, 255), False

    logger.info("[INFO] Registration complete. Recording NEW vote.")
    ok = record_new_voter(embedding, voter_full_name, voter_aadhaar)
    if ok:
        logger.info(f"[SUCCESS] Vote recorded for {voter_full_name} (****{voter_aadhaar[-4:]})")
        return f"[SUCCESS] VOTE ACCEPTED - {voter_full_name}!", (0, 255, 0), True
    else:
        logger.error("[ERROR] Failed to insert face into database.")
        return "[ERROR] DB error - try again", (0, 140, 255), False

# ── Main Registration & Camera Loop ───────────────────────────────────────────
def run_system():
    # 1. Init Database Core
    setup_collection()

    # 2. Webcam Pipeline Setup
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("[ERROR] Webcam not found.")
        return

    logger.info("[INFO] Sentinel-Vote ready. Press 'Q' to quit.")
    
    # Force explicit GUI window creation as requested
    cv2.namedWindow("[INFO] Sentinel-Vote - Biometric Voting System", cv2.WINDOW_NORMAL)
    logger.info("[INFO] Camera Started. Please blink 3 times to begin authentication.")
    
    # Initialize state variables to prevent Pyre scoping lint errors
    voter_full_name       = None
    voter_aadhaar         = None
    blink_count           = 0
    liveness_verified     = False
    vote_processed        = False

    # Session loop
    while True:
        # ── Absolute Session Reset (The "Clean Slate" Rule) ──
        # Clear All Buffers at the very top of the while True main loop
        voter_full_name       = None
        voter_aadhaar         = None
        blink_count           = 0
        liveness_verified     = False
        
        status_text           = "Please Position Your Face"
        status_color          = (255, 255, 0)
        eye_was_closed        = False
        vote_processed        = False
        session_active        = True

        # Frame loop for the current session
        while session_active:
            ret, frame = cap.read()
            if not ret: 
                return

            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            clean_frame = frame.copy()

            # Lighting Check
            gray_full  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(gray_full.mean())
            lighting_ok = MIN_BRIGHTNESS <= brightness <= MAX_BRIGHTNESS

            # Run detection
            rgb = cv2.cvtColor(clean_frame, cv2.COLOR_BGR2RGB)
            mesh_results = process_frame_for_mesh(rgb)

            is_valid  = False
            det_msg   = "No face detected"
            face_crop = None
            num_faces = len(mesh_results.multi_face_landmarks) if mesh_results.multi_face_landmarks else 0

            # Face analysis
            if num_faces == 0:
                det_msg = "[WARNING] No Face Detected - Please Position Your Face"
            elif num_faces > 1:
                det_msg = "[ALERT] Multiple Faces Detected - Only One Person Allowed"
                blink_count = 0
                eye_was_closed = False
                liveness_verified = False
            else:
                is_valid = True
                det_msg  = "Face detected securely"
                face_lm  = mesh_results.multi_face_landmarks[0]

                face_crop = extract_face_crop(clean_frame, face_lm, w, h)
                draw_face_mesh(frame, face_lm, w, h)

                # Liveness Exit Gate: Only run blink logic if NOT verified and NOT processed
                if not liveness_verified and not vote_processed:
                    lm = face_lm.landmark
                    l_ear = compute_ear(get_eye_pts(lm, LEFT_EYE_IDX, w, h))
                    r_ear = compute_ear(get_eye_pts(lm, RIGHT_EYE_IDX, w, h))
                    avg_ear = (l_ear + r_ear) / 2.0

                    if avg_ear < EYE_ASPECT_RATIO_THRESHOLD:
                        eye_was_closed = True
                    elif eye_was_closed:
                        blink_count += 1  # type: ignore
                        eye_was_closed = False
                        logger.info(f"[INFO] Blink #{blink_count} detected")

                    if blink_count >= REQUIRED_BLINKS:
                        liveness_verified = True

            # Global Logic Gating
            all_checks_passed = lighting_ok and is_valid and liveness_verified
            draw_oval_guide(frame, cx, cy, all_checks_passed)

            # Single Trigger: Only run embedding once immediately after verification
            if all_checks_passed and not vote_processed and face_crop is not None:
                s_text, s_color, _ = _run_vote_pipeline(face_crop, voter_full_name, voter_aadhaar)
                status_text, status_color = s_text, s_color
                vote_processed = True
                
                # Show output to user and immediately reset the atomic session for the next person
                draw_status_overlay(frame, w, h, status_text, status_color, blink_count, liveness_verified, num_faces)
                cv2.imshow("[INFO] Sentinel-Vote - Biometric Voting System", frame)
                cv2.waitKey(3000)
                
                session_active = False # Break inner loop to reset session variables
                continue

            # Rendering status (if not yet processed, show progress)
            if not vote_processed:
                if not lighting_ok:
                    status_text, status_color = ("[WARNING] Too Dark", (0, 200, 255)) if brightness < MIN_BRIGHTNESS else ("[WARNING] Too Bright", (0, 200, 255))
                elif num_faces != 1:
                    status_text, status_color = (det_msg, (0, 0, 255))
                elif not liveness_verified:
                    status_text, status_color = (f"Please Blink to Confirm Liveness ({blink_count}/{REQUIRED_BLINKS})", (0, 200, 255))
                else:
                    status_text, status_color = ("[INFO] All Checks Passed - Processing...", (0, 255, 0))

            draw_status_overlay(frame, w, h, status_text, status_color, blink_count, liveness_verified, num_faces)
            cv2.imshow("[INFO] Sentinel-Vote - Biometric Voting System", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), ord('Q')]:
                return

    cap.release()
    cv2.destroyAllWindows()
    logger.info("[INFO] Sentinel-Vote session ended.")

if __name__ == "__main__":
    run_system()
