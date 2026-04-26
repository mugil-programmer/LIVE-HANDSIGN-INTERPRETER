import sys, os, cv2, subprocess, json, time
import mediapipe as mp
from mediapipe import tasks
import numpy as np
from collections import deque

# Access vision module
vision = tasks.vision

# --- CONFIGURATION & INITIALIZATION ---
# Load model for hand landmark detection
hand_landmarker_model = os.path.join(os.path.dirname(__file__), 'hand_landmarker.task')
hand_options = vision.HandLandmarkerOptions(
    base_options=tasks.BaseOptions(model_asset_path=hand_landmarker_model),
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)
hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)

# Load model for face detection (using face detector)
face_model = os.path.join(os.path.dirname(__file__), 'face_landmarker.task')
if os.path.exists(face_model):
    face_options = vision.FaceDetectorOptions(
        base_options=tasks.BaseOptions(model_asset_path=face_model),
        min_detection_confidence=0.3
    )
    face_detector = vision.FaceDetector.create_from_options(face_options)
else:
    face_detector = None

# Get drawing utils
mp_draw = vision.drawing_utils

# UI State
settings_shown = False
debug_mode = False
test_mode = False
recording = False
calibration_stage = 0  # 0: Idle, 1: Open, 2: Closed, 3: Done
_current_caption = "No Hand"
caption_scale = 1.2
buttons = {}

# Smoothing & Logic State
_last_dists_ema = None
_last_thumb_ema = None
_ema_alpha = 0.45
finger_thresholds_on = None
finger_thresholds_off = None
ok_threshold = 0.05
_record_writer = None

# --- HELPER FUNCTIONS ---
def draw_button(img, key, text, rect, color=(40,40,40)):
    x1, y1, x2, y2 = rect
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
    tw, th = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0]
    cv2.putText(img, text, (x1+(x2-x1-tw)//2, y1+(y2-y1+th)//2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1)
    buttons[key] = rect

def mouse_callback(event, x, y, flags, param):
    global settings_shown, debug_mode, test_mode, recording, calibration_stage, caption_scale
    if event == cv2.EVENT_LBUTTONDOWN:
        for k, (x1, y1, x2, y2) in buttons.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                if k == 'settings': settings_shown = not settings_shown
                elif k == 'toggle_debug': debug_mode = not debug_mode
                elif k == 'record': recording = not recording
                elif k == 'calibrate': calibration_stage = 1
                elif k == 'size_plus': caption_scale += 0.1
                elif k == 'size_minus': caption_scale = max(0.4, caption_scale - 0.1)

def get_metrics(lm):
    tips, bases = [4,8,12,16,20], [2,6,10,14,18]
    dists = [np.hypot(lm[t].x - lm[b].x, lm[t].y - lm[b].y) for t, b in zip(tips, bases)]
    thumb_idx = np.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
    return dists, thumb_idx

def draw_hand_landmarks(img, landmarks, w, h, color=(0, 255, 0)):
    """Draw hand landmarks on image using OpenCV."""
    # Hand landmark connections (from mediapipe)
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),  # Index
        (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
        (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
        (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        (5, 9), (9, 13), (13, 17),  # Palm
    ]
    
    # Draw connections
    for start, end in connections:
        start_pos = (int(landmarks[start].x * w), int(landmarks[start].y * h))
        end_pos = (int(landmarks[end].x * w), int(landmarks[end].y * h))
        cv2.line(img, start_pos, end_pos, color, 2)
    
    # Draw landmarks (joints)
    for landmark in landmarks:
        pos = (int(landmark.x * w), int(landmark.y * h))
        cv2.circle(img, pos, 5, color, -1)

# --- MAIN LOOP ---
cap = cv2.VideoCapture(0)
cv2.namedWindow("Full Hand Demo")
cv2.setMouseCallback("Full Hand Demo", mouse_callback)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process Face & Hands
    # Convert to MediaPipe Image format
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    
    hand_detection_result = hand_landmarker.detect(mp_image)
    face_detection_result = face_detector.detect(mp_image) if face_detector else None

    # UI: Settings Button
    draw_button(frame, 'settings', 'MENU', (10, 10, 100, 50))
    if settings_shown:
        draw_button(frame, 'toggle_debug', f'Debug: {debug_mode}', (10, 60, 180, 100))
        draw_button(frame, 'record', f'REC: {recording}', (10, 110, 180, 150))
        draw_button(frame, 'calibrate', 'Calibrate', (10, 160, 180, 200))
        draw_button(frame, 'size_plus', 'Text +', (10, 210, 90, 250))
        draw_button(frame, 'size_minus', 'Text -', (100, 210, 180, 250))

    # Recording Logic
    if recording:
        if _record_writer is None:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            _record_writer = cv2.VideoWriter('output.mp4', fourcc, 20.0, (w, h))
        _record_writer.write(frame)
        cv2.circle(frame, (w-30, 30), 10, (0, 0, 255), -1)

    # Face Drawing
    if face_detection_result and face_detection_result.detections:
        for det in face_detection_result.detections:
            bbox = det.bounding_box
            x_min = int(bbox.origin_x)
            y_min = int(bbox.origin_y)
            x_max = int(bbox.origin_x + bbox.width)
            y_max = int(bbox.origin_y + bbox.height)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0,255,255), 2)

    # Hand Processing
    if hand_detection_result and hand_detection_result.hand_landmarks:
        for hand_idx, landmarks in enumerate(hand_detection_result.hand_landmarks):
            # Draw hand landmarks
            draw_hand_landmarks(frame, landmarks, w, h)
            
            # Create a simple landmark object for get_metrics compatibility
            class SimpleLandmark:
                def __init__(self, x, y):
                    self.x = x
                    self.y = y
            
            lm_list = [SimpleLandmark(lm.x, lm.y) for lm in landmarks]
            dists, thumb_idx = get_metrics(lm_list)
            
            # EMA Smoothing
            if _last_dists_ema is None: _last_dists_ema = np.array(dists)
            else: _last_dists_ema = _ema_alpha * np.array(dists) + (1-_ema_alpha) * _last_dists_ema
            
            # Calibration Logic
            if calibration_stage == 1:
                cv2.putText(frame, "Hold OPEN Hand", (w//2-100, h//2), 1, 2, (0,255,0), 2)
                # (In full version, collect samples over N frames)
                finger_thresholds_on = _last_dists_ema * 0.8
                calibration_stage = 2
            
            # Gesture Detection
            total_raised = sum([1 for d in _last_dists_ema if d > 0.05])
            gesture = f"Raised: {total_raised}"
            if thumb_idx < ok_threshold: gesture = "OK Sign"
            
            cv2.putText(frame, gesture, (10, h-50), 1, caption_scale, (255,255,255), 2)

    cv2.imshow("Full Hand Demo", frame)
    if cv2.waitKey(1) & 0xFF in [27, ord('q')]: break

if _record_writer: _record_writer.release()
hand_landmarker.close()
if face_detector: face_detector.close()
cap.release()
cv2.destroyAllWindows()