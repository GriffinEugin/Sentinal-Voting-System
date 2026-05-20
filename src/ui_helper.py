"""
ui_helper.py
Contains all OpenCV-based user interface drawing components, 
including the custom Registration form screen.
"""

import cv2 # type: ignore
import numpy as np # type: ignore
from mediapipe.python.solutions import face_mesh as mp_face_mesh # type: ignore
from mediapipe.python.solutions import drawing_utils as mp_drawing # type: ignore

def show_registration_screen() -> tuple[str, str]:
    """
    Display a full-screen dark-themed OpenCV input form.
    Returns (voter_full_name:str, voter_aadhaar:str) after validation.
    The named window is destroyed before returning.
    """
    WIN_NAME = "Sentinel-Vote Registration"
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, 820, 520)

    name_text    = ""
    aadhaar_text = ""
    active_field = 0   
    error_msg    = ""
    frame_count  = 0

    BG_COLOR       = (22, 22, 35)
    TITLE_COLOR    = (240, 240, 240)
    LABEL_COLOR    = (170, 170, 170)
    ACTIVE_COLOR   = (0, 215, 0)
    INACTIVE_COLOR = (85, 85, 100)
    ERROR_COLOR    = (60, 60, 230)
    HINT_COLOR     = (110, 110, 125)
    DIVIDER_COLOR  = (55, 55, 75)
    INPUT_BG       = (38, 38, 55)

    def fmt_aadhaar(raw: str) -> str:
        groups = [raw[int(i):int(i+4)] for i in range(0, len(raw), 4)] # type: ignore
        return " ".join(groups)

    while True:
        frame_count += 1
        canvas = np.full((520, 820, 3), BG_COLOR, dtype=np.uint8)

        # Title bar
        cv2.putText(canvas, "SENTINEL-VOTE  |  Voter Registration",
                    (38, 52), cv2.FONT_HERSHEY_DUPLEX, 0.88, TITLE_COLOR, 2, cv2.LINE_AA)
        cv2.line(canvas, (38, 72), (782, 72), DIVIDER_COLOR, 2)
        cv2.putText(canvas, "Please enter your details to begin the voting process.",
                    (38, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.52, LABEL_COLOR, 1, cv2.LINE_AA)

        # Field 1: Full Name
        name_border = ACTIVE_COLOR if active_field == 0 else INACTIVE_COLOR
        cv2.putText(canvas, "Full Name",
                    (38, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.58, LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (38, 160), (782, 210), INPUT_BG, -1)
        cv2.rectangle(canvas, (38, 160), (782, 210), name_border, 2)

        display_name = name_text + ("|" if active_field == 0 and (frame_count // 20) % 2 == 0 else "")
        cv2.putText(canvas, display_name,
                    (52, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TITLE_COLOR, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{len(name_text)}/40",
                    (748, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.43, HINT_COLOR, 1, cv2.LINE_AA)

        # Field 2: Aadhaar Number
        aadh_border = ACTIVE_COLOR if active_field == 1 else INACTIVE_COLOR
        cv2.putText(canvas, "Aadhaar Number  (12 digits)",
                    (38, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.58, LABEL_COLOR, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (38, 260), (782, 310), INPUT_BG, -1)
        cv2.rectangle(canvas, (38, 260), (782, 310), aadh_border, 2)

        display_aadhaar = fmt_aadhaar(aadhaar_text) + ("|" if active_field == 1 and (frame_count // 20) % 2 == 0 else "")
        cv2.putText(canvas, display_aadhaar,
                    (52, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TITLE_COLOR, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{len(aadhaar_text)}/12",
                    (748, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.43, HINT_COLOR, 1, cv2.LINE_AA)

        # Error message
        if error_msg:
            cv2.putText(canvas, error_msg,
                        (38, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.60, ERROR_COLOR, 2, cv2.LINE_AA)

        # Instructions
        cv2.line(canvas, (38, 430), (782, 430), DIVIDER_COLOR, 1)
        cv2.putText(canvas,
                    "Press TAB to switch fields  |  Press ENTER to confirm  |  Backspace to delete",
                    (38, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.46, HINT_COLOR, 1, cv2.LINE_AA)

        cv2.imshow(WIN_NAME, canvas)
        key = cv2.waitKey(30) & 0xFF

        if key == 9:        # TAB
            active_field = 1 - active_field
            error_msg = ""
        elif key == 8:      # Backspace
            if active_field == 0 and name_text:
                name_text = name_text[:-1]
            elif active_field == 1 and aadhaar_text:
                aadhaar_text = aadhaar_text[:-1]
            error_msg = ""
        elif key == 13:     # ENTER
            if not name_text.strip():
                error_msg = "[ERROR] Full Name cannot be empty"
            elif len(aadhaar_text) != 12:
                error_msg = "[ERROR] Aadhaar must be exactly 12 digits"
            else:
                cv2.destroyWindow(WIN_NAME)
                return name_text.strip(), aadhaar_text
        elif key != 255:    # Printable character
            if key == 32 or (65 <= key <= 90) or (97 <= key <= 122):
                if active_field == 0 and len(name_text) < 40:
                    name_text += chr(key)
                    error_msg = ""
            elif 48 <= key <= 57:
                if active_field == 1 and len(aadhaar_text) < 12:
                    aadhaar_text += chr(key)
                    error_msg = ""

    return "", ""

def display_already_voted_alert(matched_name: str, masked_aadhaar: str):
    """Shows an immediate blocking native alert if the Aadhaar is a duplicate."""
    WIN_MSG = "Sentinel-Vote Alert"
    cv2.namedWindow(WIN_MSG, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_MSG, 600, 200)
    canvas = np.full((200, 600, 3), (22, 22, 35), dtype=np.uint8)
    cv2.putText(canvas, f"[ALERT] ALREADY VOTED", (50, 60), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(canvas, f"Name: {matched_name}", (50, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(canvas, f"Aadhaar: {masked_aadhaar}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.imshow(WIN_MSG, canvas)
    cv2.waitKey(4000)
    cv2.destroyWindow(WIN_MSG)

def draw_oval_guide(frame, cx: int, cy: int, all_checks_passed: bool):
    """Draws the target oval on the live video frame."""
    oval_color = (0, 255, 0) if all_checks_passed else (0, 0, 255)
    cv2.ellipse(frame, (cx, cy), (150, 200), 0, 0, 360, oval_color, 2)

def draw_face_mesh(frame, face_lm, w: int, h: int):
    """Draws the complete 468 point mesh and bounding rect on the video frame."""
    mp_drawing.draw_landmarks(
        image=frame,
        landmark_list=face_lm,
        connections=mp_face_mesh.FACEMESH_TESSELATION,
        landmark_drawing_spec=None,
        connection_drawing_spec=mp_drawing.DrawingSpec(
            color=(0, 200, 200), thickness=1, circle_radius=1
        ),
    )
    
    x_coords = [int(lm_pt.x * w) for lm_pt in face_lm.landmark]
    y_coords = [int(lm_pt.y * h) for lm_pt in face_lm.landmark]
    x_min, x_max = max(0, min(x_coords)), min(w, max(x_coords))
    y_min, y_max = max(0, min(y_coords)), min(h, max(y_coords))

    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    cv2.putText(frame, "Detected", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

def draw_status_overlay(frame, w, h, status_text, status_color, blink_count, liveness_confirmed, faces_detected):
    """Draws the main status bar and the liveness counters at the bottom of the screen."""
    cv2.putText(frame, status_text, (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    cv2.putText(frame, "V=Vote  Q=Quit", (w - 220, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    if faces_detected == 1:
        cv2.putText(
            frame,
            f"Blinks: {blink_count}  Liveness: {'YES' if liveness_confirmed else 'NO'}",
            (10, h - 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 1,
        )
