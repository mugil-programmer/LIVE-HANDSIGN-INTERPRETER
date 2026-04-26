import sys
import os
import cv2
import mediapipe as mp
import numpy as np
import subprocess

# Simple fullscreen two-hand demo
# Quit: ESC or 'q'

# Backend selection: try Solutions first, then Tasks (if model provided)
USE_SOLUTIONS = hasattr(mp, 'solutions')
USE_TASKS = False
landmarker = None
vision = None
face_detector = None  # Initialize early to avoid NameError
if USE_SOLUTIONS:
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_face = mp.solutions.face_detection
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    face_detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.3)
else:
    try:
        from mediapipe.tasks.python import vision as mp_tasks_vision
        from mediapipe.tasks.python.vision import hand_landmarker as hl
        from mediapipe.tasks.python.vision.core import image as mp_image  # image helper for this mediapipe build
        from mediapipe.tasks.python.core import base_options as base_options_lib
        USE_TASKS = True
        vision = mp_tasks_vision
    except Exception as e:
        print("mediapipe Tasks API not available:", e)
        USE_TASKS = False

    if USE_TASKS:
        model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
        if os.path.exists(model_path):
            try:
                options = hl.HandLandmarkerOptions(
                    base_options=base_options_lib.BaseOptions(model_asset_path=model_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                landmarker = hl.HandLandmarker.create_from_options(options)
                print(f"Using Tasks HandLandmarker model at: {model_path}")
            except Exception as e:
                print("Failed to create HandLandmarker:", e)
                landmarker = None
        else:
            print("MediaPipe Solutions not available and 'hand_landmarker.task' not found.")
            print("Place the model file next to this script or ask me to download it.")
    
    # Face detection only available in Solutions API (not in Tasks)
    # Skip this for Tasks backend since mp.solutions won't be available
    face_detector = None  # Already initialized at top


if not USE_SOLUTIONS and not landmarker:
    print("No supported MediaPipe backend available. Install a mediapipe package with 'mp.solutions' or provide 'hand_landmarker.task'.")
    sys.exit(1)

# Load LSTM gesture model if available
gesture_model = None
gesture_labels = None
HAS_TORCH = False
try:
    import torch
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

if HAS_TORCH:
    # Try to load the default gesture model
    model_candidates = [
        'model_pipeline.pt',
        'model_balanced.pt',
        'model_aug.pt',
        'model.pt'
    ]
    model_loaded = False
    for model_file in model_candidates:
        model_path = os.path.join(os.path.dirname(__file__), model_file)
        if os.path.exists(model_path):
            try:
                checkpoint = torch.load(model_path, map_location='cpu')
                
                # Handle checkpoint format: dict with 'model_state', 'labels', etc.
                if isinstance(checkpoint, dict) and 'model_state' in checkpoint:
                    # Import model class for reconstruction
                    from train_baseline import LSTMClassifier
                    
                    model_state = checkpoint['model_state']
                    gesture_labels = checkpoint.get('labels', ['Fist', 'Open Hand', 'Peace', 'Thumbs Up'])
                    hidden_size = checkpoint.get('hidden', 64)
                    num_layers = checkpoint.get('layers', 2)
                    seq_len = checkpoint.get('seq_len', 30)
                    
                    # Recreate model
                    num_classes = len(gesture_labels)
                    gesture_model = LSTMClassifier(input_size=63, hidden_size=hidden_size, 
                                                   num_layers=num_layers, num_classes=num_classes)
                    gesture_model.load_state_dict(model_state)
                    gesture_model.eval()
                    print(f"✓ Loaded gesture model from {model_file}")
                    print(f"  Labels: {gesture_labels}")
                    model_loaded = True
                    break
                else:
                    # Old format: direct model
                    gesture_model = checkpoint
                    gesture_model.eval()
                    gesture_labels = checkpoint.get('labels', ['Fist', 'Open Hand', 'Peace', 'Thumbs Up'])
                    print(f"✓ Loaded gesture model from {model_file}")
                    model_loaded = True
                    break
            except Exception as e:
                print(f"✗ Failed to load {model_file}: {e}")
                gesture_model = None
    if not model_loaded:
        print("⚠ No gesture model found - LSTM predictions disabled")

# Suppress verbose OpenCV logs
import logging
logging.getLogger('cv2').setLevel(logging.CRITICAL)

cap = cv2.VideoCapture(0)

# Check if camera is available
if not cap.isOpened():
    print("✗ ERROR: Camera (dev/video0) not available or not accessible")
    print("  This application requires a connected camera.")
    print("  To use with mock data, modify the script to use mock_capture.py")
    sys.exit(1)
else:
    print("✓ Camera initialized successfully")

CAPTURE_WIDTH = 1280
CAPTURE_HEIGHT = 720

# UI / caption settings
caption_scale = 1.2
settings_shown = False
debug_mode = False
test_mode = False
buttons = {}

# Hand-near-face smoothing parameters (to reduce jitter)
_HAND_NEAR_FACE_ON_FRAMES = 3   # require this many consecutive detections to turn ON
_HAND_NEAR_FACE_OFF_FRAMES = 3  # require this many consecutive misses to turn OFF
# internal state for smoothing
_hand_near_face_consec = 0
_hand_near_face_miss = 0
_hand_near_face_state = False


def draw_button(img, key, text, rect, color=(40,40,40)):
    x1,y1,x2,y2 = rect
    cv2.rectangle(img, (x1,y1), (x2,y2), color, -1)
    cv2.rectangle(img, (x1,y1), (x2,y2), (255,255,255), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    ts = 0.6
    tw, th = cv2.getTextSize(text, font, ts, 1)[0]
    tx = x1 + (x2-x1 - tw)//2
    ty = y1 + (y2-y1 + th)//2
    cv2.putText(img, text, (tx,ty), font, ts, (255,255,255), 1, cv2.LINE_AA)
    buttons[key] = rect




def mouse_callback(event, x, y, flags, param):
    global settings_shown, caption_scale, running, debug_mode, test_mode, calibration_stage, _calib_open_samples, _calib_closed_samples
    global _collect_label, _collect_frames, _collect_samples
    global recording, record_toggle_request, _record_toggle_state
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    for k, rect in list(buttons.items()):
        x1,y1,x2,y2 = rect
        if x1 <= x <= x2 and y1 <= y <= y2:
            if k == 'settings':
                settings_shown = not settings_shown
            elif k == 'size_plus':
                caption_scale += 0.1
            elif k == 'size_minus':
                caption_scale = max(0.4, caption_scale - 0.1)
            elif k == 'toggle_debug':
                debug_mode = not debug_mode
                print(f"Debug mode {'ON' if debug_mode else 'OFF'}")
            elif k == 'toggle_test':
                test_mode = not test_mode
                print(f"Test mode {'ON' if test_mode else 'OFF'}")
            elif k == 'record':
                # Request toggle; actual start/stop uses frame size so handled in main loop
                record_toggle_request = True
                _record_toggle_state = (not recording)
                print(f"Record {'start' if _record_toggle_state else 'stop'} requested")
            elif k == 'dataset':
                # Launch dataset viewer in new process
                try:
                    subprocess.Popen([sys.executable, 'dataset_viewer.py'], 
                                   stdin=subprocess.DEVNULL, 
                                   stdout=subprocess.PIPE, 
                                   stderr=subprocess.PIPE)
                    print('Launched dataset viewer')
                except Exception as e:
                    print(f'Failed to launch dataset viewer: {e}')
            elif k == 'hand_mapper':
                # Launch hand mapper in new process
                try:
                    subprocess.Popen([sys.executable, 'hand_mapper.py'],
                                   stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE)
                    print('Launched hand mapper')
                except Exception as e:
                    print(f'Failed to launch hand mapper: {e}')
            elif k == 'assign_left':
                assign_left_request = True
                print('Assign left requested')
            elif k == 'assign_right':
                assign_right_request = True
                print('Assign right requested')
            elif k == 'calibrate':
                # start a fresh two-stage calibration
                calibration_stage = 1
                _calib_open_samples = []
                _calib_closed_samples = []
                print('Calibration started: SHOW AN OPEN HAND in the camera center')
            elif k == 'reset_calib':
                _reset_calibration()
                print('Calibration state reset')

            elif k == 'quit':
                running = False

def finger_states(hand_landmarks):
    # hand_landmarks: Solutions Landmarks (has .landmark list)
    tips = [4,8,12,16,20]
    bases = [2,6,10,14,18]
    states = []
    global _last_finger_states
    for i,(t,b) in enumerate(zip(tips,bases)):
        dx = hand_landmarks.landmark[t].x - hand_landmarks.landmark[b].x
        dy = hand_landmarks.landmark[t].y - hand_landmarks.landmark[b].y
        dnorm = (dx*dx + dy*dy)**0.5
        # Prefer EMA distances if available, else use current frame dnorm
        val = _last_dists_ema[i] if (_last_dists_ema is not None) else dnorm
        if finger_thresholds_on is not None and finger_thresholds_off is not None:
            if val >= finger_thresholds_on[i]:
                s = 1
            elif val <= finger_thresholds_off[i]:
                s = 0
            else:
                s = _last_finger_states[i]
            _last_finger_states[i] = s
            states.append(s)
        else:
            states.append(1 if hand_landmarks.landmark[t].y < hand_landmarks.landmark[b].y else 0)
    return states

def finger_states_from_normalized(norm_landmarks):
    tips = [4,8,12,16,20]
    bases = [2,6,10,14,18]
    st = []
    global _last_finger_states
    for i,(t,b) in enumerate(zip(tips,bases)):
        dx = norm_landmarks[t].x - norm_landmarks[b].x
        dy = norm_landmarks[t].y - norm_landmarks[b].y
        dnorm = (dx*dx + dy*dy)**0.5
        val = _last_dists_ema[i] if (_last_dists_ema is not None) else dnorm
        if finger_thresholds_on is not None and finger_thresholds_off is not None:
            if val >= finger_thresholds_on[i]:
                s = 1
            elif val <= finger_thresholds_off[i]:
                s = 0
            else:
                s = _last_finger_states[i]
            _last_finger_states[i] = s
            st.append(s)
        else:
            st.append(1 if norm_landmarks[t].y < norm_landmarks[b].y else 0)
    return st

def detect_basic_sign(states):
    total = sum(states)
    if states == [1,0,0,0,0]:
        return 'Thumbs Up (Yes)'
    if total == 0:
        return 'Fist (Stop)'
    if total == 5:
        return 'Open Hand (Hello)'
    if states[1]==1 and states[2]==1 and states[0]==0 and states[3]==0 and states[4]==0:
        return 'Peace/No'
    return None

def hand_center_px(landmarks, w, h):
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return int(np.mean(xs)*w), int(np.mean(ys)*h)

def hand_center_normalized(landmarks):
    """Get hand center in normalized coordinates (0-1)."""
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    return np.mean(xs), np.mean(ys)

def draw_face_detection(img, detections):
    """Draw detected faces on frame."""
    if not detections:
        return
    
    try:
        if not hasattr(detections, 'detections') or not detections.detections:
            return
        
        h, w = img.shape[:2]
        for detection in detections.detections:
            try:
                bbox = detection.location_data.relative_bounding_box
                x1 = int(bbox.xmin * w)
                y1 = int(bbox.ymin * h)
                x2 = int((bbox.xmin + bbox.width) * w)
                y2 = int((bbox.ymin + bbox.height) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(img, 'Face', (max(0, x1), max(10, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            except Exception:
                pass
    except Exception:
        pass

def detect_two_hand_gesture(ls, rs, lc, rc, w, h):
    d = np.hypot(lc[0]-rc[0], lc[1]-rc[1])
    thresh = min(w,h)*0.2
    if sum(ls)==5 and sum(rs)==5 and d < thresh:
        return 'Hands Together'
    if sum(ls)==0 and sum(rs)==0 and d < thresh:
        return 'Both Fists'
    return None

def detect_hand_near_face(hand_landmarks, face_detections, w, h):
    """Detect if hand is near a detected face.
    Uses both the hand centroid and the minimum distance from any landmark to the face center.
    Returns: True if hand is close to face, False otherwise
    """
    if not hand_landmarks or not face_detections:
        return False

    try:
        if not hasattr(face_detections, 'detections') or not face_detections.detections:
            return False

        # Convert landmarks to pixel coordinates
        pts = np.array([[lm.x * w, lm.y * h] for lm in hand_landmarks], dtype=np.float32)
        hand_cx, hand_cy = pts.mean(axis=0)

        # Check distance to each detected face
        for detection in face_detections.detections:
            try:
                bbox = detection.location_data.relative_bounding_box
                face_center_x = (bbox.xmin + bbox.width / 2) * w
                face_center_y = (bbox.ymin + bbox.height / 2) * h
                face_width = bbox.width * w
                face_height = bbox.height * h

                # Distances: centroid and minimum landmark distance
                centroid_dist = float(np.hypot(hand_cx - face_center_x, hand_cy - face_center_y))
                min_dist = float(np.min(np.hypot(pts[:, 0] - face_center_x, pts[:, 1] - face_center_y)))

                # Threshold: base it on face bbox diagonal (more robust than width+height sum)
                face_threshold = np.hypot(face_width, face_height) * 0.9

                # Hand considered near if any landmark is within the face threshold (touching/close)
                # or if the hand centroid is reasonably close to the face (e.g., palm near face)
                if min_dist < face_threshold or centroid_dist < face_threshold * 1.2:
                    if debug_mode:
                        print(f"✓ Hand near face: min_dist={min_dist:.1f} centroid_dist={centroid_dist:.1f} thr={face_threshold:.1f}")
                    return True
            except Exception:
                pass
    except Exception:
        pass

    return False


def update_hand_near_face_state(detected):
    """Debounced update for 'hand near face' using separate consecutive-detect and consecutive-miss counters.
    Returns the debounced boolean state (True if hand considered near face).
    """
    global _hand_near_face_consec, _hand_near_face_miss, _hand_near_face_state
    try:
        if detected:
            _hand_near_face_consec += 1
            _hand_near_face_miss = 0
            if _hand_near_face_consec >= _HAND_NEAR_FACE_ON_FRAMES:
                _hand_near_face_state = True
        else:
            _hand_near_face_miss += 1
            _hand_near_face_consec = 0
            if _hand_near_face_miss >= _HAND_NEAR_FACE_OFF_FRAMES:
                _hand_near_face_state = False
        if debug_mode:
            print(f"DEBUG: hand_near_face_consec={_hand_near_face_consec} miss={_hand_near_face_miss} state={_hand_near_face_state}")
        return _hand_near_face_state
    except Exception:
        return detected


# --- Test Mode helpers ---
def draw_test_overlay_solutions(img, lm, w, h):
    # Draw tip<->base lines and distances
    tips = [4,8,12,16,20]
    bases = [2,6,10,14,18]
    info = []
    for t,b in zip(tips,bases):
        p1 = lm.landmark[t]
        p2 = lm.landmark[b]
        x1,y1 = int(p1.x*w), int(p1.y*h)
        x2,y2 = int(p2.x*w), int(p2.y*h)
        cv2.line(img, (x1,y1), (x2,y2), (200,100,0), 1)
        dx = p1.x - p2.x
        dy = p1.y - p2.y
        dnorm = (dx*dx + dy*dy)**0.5
        dpx = int(((x1-x2)**2 + (y1-y2)**2)**0.5)
        mx,my = (x1+x2)//2, (y1+y2)//2
        cv2.putText(img, f"{dnorm:.3f}", (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,0),1)
        info.append(dnorm)
    return info

def draw_test_overlay_tasks(img, lm, w, h):
    tips = [4,8,12,16,20]
    bases = [2,6,10,14,18]
    info = []
    for t,b in zip(tips,bases):
        p1 = lm[t]
        p2 = lm[b]
        x1,y1 = int(p1.x*w), int(p1.y*h)
        x2,y2 = int(p2.x*w), int(p2.y*h)
        cv2.line(img, (x1,y1), (x2,y2), (100,200,0), 1)
        dx = p1.x - p2.x
        dy = p1.y - p2.y
        dnorm = (dx*dx + dy*dy)**0.5
        mx,my = (x1+x2)//2, (y1+y2)//2
        cv2.putText(img, f"{dnorm:.3f}", (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200,200,0),1)
        info.append(dnorm)
    return info

# runtime / UI state
running = True
# caption smoothing: require N consistent frames before committing caption
_last_candidate = None
_candidate_count = 0
_STABLE_THRESHOLD = 3  # require more stability for consistent captions
_current_caption = 'No Hand'
# debug helper
_debug_last_hand_count = -1

# Video recording state
recording = False
_record_writer = None
_record_dir = 'recordings'
_record_start_time = None
_record_frame_count = 0
_record_fps = None
# Mouse request hook: mouse callback can't start writer (no frame size), so request main loop
record_toggle_request = False
_record_toggle_state = False

# Assignment requests for mapping detected gestures to left/right actions
assign_left_request = False
assign_right_request = False
last_classified_left = None
last_classified_right = None
HAND_SIDE_MAP_FILE = 'hand_side_map.json'
side_map = {}

# Collection & classifier state
_collect_label = None
_collect_frames = 0
_collect_samples = {}
_classifier = {}
_classifier_thresh = 0.85
_COLLECT_TARGET = 28

# Auto-collection for lightweight centroid classifier (DISABLED - use trained classifier.json)
_auto_samples = {}  # label -> list of landmark feature arrays
_AUTO_MIN_SAMPLES = 20  # (not used - auto-collection disabled)
_auto_collect_skip = 3  # collect every N frames to reduce correlation
_frame_counter = 0
_AUTO_COLLECTION_ENABLED = False  # Set to True only if you want to retrain from live capture

# Gesture model state (LSTM-based)
_gesture_buffer = []  # temporal buffer of hand landmarks (T, 21, 3)
_gesture_buffer_len = 30  # sequence length for LSTM
_gesture_pred_smooth = 5  # smooth predictions over N frames
_gesture_pred_history = []  # history of model predictions
_gesture_last_pred = None  # last stable gesture prediction
_gesture_conf_threshold = 0.5  # confidence threshold for gesture display


def _maybe_collect_auto(label, feat):
    """Collect feature vector (avg_probs) under a high-confidence label and
    recompute centroids once we have enough samples for a label."""
    global _auto_samples
    # feat is expected to be a feature vector (np.ndarray) matching the
    # training format (63-dimensional normalized landmark features).
    lst = _auto_samples.setdefault(label, [])
    lst.append(feat.tolist() if isinstance(feat, np.ndarray) else list(feat))
    cnt = len(lst)
    if cnt == _AUTO_MIN_SAMPLES:
        _recompute_centroids()
        print(f'Auto-collected {cnt} samples for label {label}; recomputed centroids.')


def _recompute_centroids():
    """Compute centroid per label from _auto_samples and save to classifier.json"""
    global _classifier, _classifier_thresh
    centroids = {}
    for label, samples in _auto_samples.items():
        if len(samples) == 0:
            continue
        arr = np.stack(samples, axis=0)
        centroids[label] = arr.mean(axis=0).tolist()
    _classifier = {k:np.array(v) for k,v in centroids.items()}
    # keep a conservative threshold; can be tuned later
    _classifier_thresh = 0.6
    try:
        import json
        # If an existing classifier.json exists, ensure dimensionality matches
        # the new centroids before overwriting. If incompatible, save the new
        # centroids to a separate file and warn instead of clobbering.
        if os.path.exists('classifier.json'):
            try:
                old = json.load(open('classifier.json'))
                old_centroids = old.get('centroids', {})
                if old_centroids:
                    first_old = next(iter(old_centroids.values()))
                    old_dim = len(first_old)
                    first_new = next(iter(centroids.values()))
                    new_dim = len(first_new)
                    if old_dim != new_dim:
                        fname = 'classifier_new_centroids.json'
                        with open(fname, 'w') as f:
                            json.dump({'centroids': centroids, 'threshold': _classifier_thresh}, f)
                        print(f'⚠ Detected incompatible centroid dimensionality ({old_dim} != {new_dim}).')
                        print(f'  Saved new centroids to {fname} instead of overwriting classifier.json')
                        return
            except Exception:
                pass
        with open('classifier.json','w') as f:
            json.dump({'centroids': centroids, 'threshold': _classifier_thresh}, f)
        print(f'✓ Saved classifier.json from auto samples with labels: {list(centroids.keys())}')
    except Exception as e:
        print(f'✗ Failed to save classifier.json: {e}')


def _train_classifier():
    """Compute centroids from _collect_samples and save to classifier.json"""
    global _classifier
    import json
    centroids = {}
    for label, samples in _collect_samples.items():
        if len(samples) == 0:
            continue
        arr = np.stack(samples, axis=0)
        centroids[label] = arr.mean(axis=0).tolist()
    try:
        # Guard overwriting existing classifier.json when dimensionality differs
        if os.path.exists('classifier.json'):
            try:
                old = json.load(open('classifier.json'))
                old_centroids = old.get('centroids', {})
                if old_centroids:
                    first_old = next(iter(old_centroids.values()))
                    old_dim = len(first_old)
                    first_new = next(iter(centroids.values()))
                    new_dim = len(first_new)
                    if old_dim != new_dim:
                        fname = 'classifier_new_centroids.json'
                        with open(fname, 'w') as f:
                            json.dump({'centroids': centroids, 'threshold': _classifier_thresh}, f)
                        print(f'⚠ Detected incompatible centroid dimensionality ({old_dim} != {new_dim}).')
                        print(f'  Saved new centroids to {fname} instead of overwriting classifier.json')
                        # still update runtime classifier from new centroids
                        _classifier = {k:np.array(v) for k,v in centroids.items()}
                        return
            except Exception:
                pass
        with open('classifier.json','w') as f:
            json.dump({'centroids': centroids, 'threshold': _classifier_thresh}, f)
        print(f'✓ Saved classifier.json with trained centroids: {list(centroids.keys())}')
    except Exception as e:
        print(f'✗ Failed to save classifier.json: {e}')
    # update runtime classifier
    _classifier = {k:np.array(v) for k,v in centroids.items()}


def extract_landmark_features(landmarks):
    """Extract normalized 63-dimensional feature vector from hand landmarks.
    Matches format used by train_from_coordinates.py"""
    try:
        # Get wrist position (landmark 0)
        wrist_x = landmarks[0].x
        wrist_y = landmarks[0].y
        wrist_z = landmarks[0].z if hasattr(landmarks[0], 'z') else 0.0
        
        # Normalize all landmarks relative to wrist
        features = []
        for lm in landmarks:
            features.extend([
                lm.x - wrist_x,
                lm.y - wrist_y,
                (lm.z if hasattr(lm, 'z') else 0.0) - wrist_z
            ])
        feat_arr = np.array(features, dtype=np.float32)
        if debug_mode:
            print(f"✓ Extracted features: shape={feat_arr.shape}, mean={np.mean(feat_arr):.4f}")
        return feat_arr
    except Exception as e:
        print(f"✗ Feature extraction error: {e}")
        return None

def _classify_by_centroid(landmarks):
    """Classify hand landmarks using centroid distance.
    landmarks: hand landmarks (Solutions Landmark objects or sequence with x,y,z)
    Returns: (label, dist) for nearest centroid or (None, None) if not within threshold."""
    if landmarks is None or not _classifier:
        return None, None
    
    features = extract_landmark_features(landmarks)
    if features is None:
        return None, None
    
    best_label = None
    best_dist = None
    for label, centroid in _classifier.items():
        try:
            centroid_arr = np.array(centroid) if not isinstance(centroid, np.ndarray) else centroid
            d = float(np.linalg.norm(features - centroid_arr))
        except Exception:
            d = float('inf')
        if best_dist is None or d < best_dist:
            best_dist = d
            best_label = label
    
    if debug_mode and best_dist is not None:
        print(f"Centroid match: {best_label} dist={best_dist:.3f} threshold={_classifier_thresh}")
    
    if best_dist is not None and best_dist <= _classifier_thresh:
        return best_label, best_dist
    return None, None

# Calibration state
calibration_stage = 0  # 0=idle, 1=open hand, 2=fist, 3=done
_calib_open_samples = []
_calib_closed_samples = []
_CALIB_FRAMES = 40
# Hysteresis thresholds (set after calibration)
finger_thresholds_on = None  # will be list of 5 thresholds for turning a finger ON (open)
finger_thresholds_off = None  # will be list of 5 thresholds for turning a finger OFF (closed)
ok_threshold = 0.05  # normalized thumb-index distance (lower is closer)
# EMA smoothing for distances
_last_dists_ema = None
_last_thumb_ema = None
_ema_alpha = 0.45
_last_finger_states = [0,0,0,0,0]
# Temporal buffers for probs and sign stability
from collections import deque
_PROB_BUFFER_LEN = 8
_PROB_AVG_MIN = 4
_probs_buffer = deque(maxlen=_PROB_BUFFER_LEN)
_sign_history = deque(maxlen=6)
_NUMBER_STABLE = 4
# Gesture thresholds (tunable)
# per-finger probability thresholds
PROB_ON = 0.55    # extension prob to consider finger ON (used for numbers)
PROB_HIGH = 0.78  # high confidence (used for Thumbs/Peace decisions)
PROB_LOW = 0.38   # considered OFF

# Open-hand priority: if at least OPEN_PRIOR_COUNT fingers have prob >= OPEN_PRIOR_PROB
OPEN_PRIOR_PROB = 0.50
OPEN_PRIOR_COUNT = 3

# Fist gating (require all probs <= FIST_MAX_PROB + geometric/raw states)
FIST_MAX_PROB = 0.25

# What counts as a strong extension for auto-collection / number confirmation
NUM_EXT_HIGH = 0.75

# Auto-collect thresholds
AUTO_COLLECT_OPEN_PROB = 0.80
AUTO_COLLECT_SKIP = 3  # frames between auto collects
# Load existing calibration if available
try:
    import json
    if os.path.exists('calibration.json'):
        with open('calibration.json','r') as f:
            data = json.load(f)
            if data.get('finger_thresholds_on'):
                finger_thresholds_on = np.array(data.get('finger_thresholds_on'))
                finger_thresholds_off = np.array(data.get('finger_thresholds_off')) if data.get('finger_thresholds_off') else None
            else:
                # backwards compat: single array previously stored
                old = data.get('finger_thresholds')
                finger_thresholds_on = np.array(old) if old else None
                finger_thresholds_off = None
            ok_threshold = float(data.get('ok_threshold', ok_threshold))
            if finger_thresholds_on is not None:
                print('✓ Loaded calibration.json with thresholds:', finger_thresholds_on.tolist(), finger_thresholds_off.tolist() if finger_thresholds_off is not None else None, ok_threshold)
    else:
        print('⚠ calibration.json not found - auto-calibration will run on startup')
    # Load classifier centroids if present
    if os.path.exists('classifier.json'):
        with open('classifier.json','r') as f:
            clf = json.load(f)
            _classifier = {k:np.array(v) for k,v in clf.get('centroids', {}).items()}
            _classifier_thresh = float(clf.get('threshold', 0.5))  # Reduced from 0.7 for better recognition
            print('✓ Loaded classifier with labels:', list(_classifier.keys()))
            print(f'  Threshold: {_classifier_thresh}')
    else:
        print('⚠ classifier.json not found - centroid classification disabled until samples collected')
except Exception as e:
    print('✗ Failed to load calibration.json or classifier.json:', e)

def metrics_from_normalized(lm):
    """Compute normalized tip-base distances and thumb-index distance from landmarks.
    lm should be indexable sequence of landmarks with .x and .y"""
    tips = [4,8,12,16,20]
    bases = [2,6,10,14,18]
    infos = []
    for t,b in zip(tips,bases):
        dx = lm[t].x - lm[b].x
        dy = lm[t].y - lm[b].y
        infos.append((dx*dx + dy*dy)**0.5)
    dx = lm[4].x - lm[8].x
    dy = lm[4].y - lm[8].y
    thumb_index = (dx*dx + dy*dy)**0.5
    return infos, thumb_index


def _start_recording(frame, w, h):
    global recording, _record_writer, _record_start_time, _record_frame_count, _record_fps
    os.makedirs(_record_dir, exist_ok=True)
    import time
    ts = time.strftime('%Y%m%d_%H%M%S')
    fname = os.path.join(_record_dir, f'record_{ts}.mp4')
    # use a conservative, lower fps to avoid high playback speed
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:fps=24.0
    _record_fps = fps
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(fname, fourcc, fps, (w, h))
    if not writer.isOpened():
        print('Failed to open video writer for', fname)
        return False
    _record_writer = writer
    recording = True
    _record_start_time = time.time()
    _record_frame_count = 0
    print('Recording started:', fname)
    return True


def _stop_recording():
    global recording, _record_writer, _record_start_time, _record_frame_count
    if _record_writer is not None:
        try:
            _record_writer.release()
        except Exception:
            pass
    if recording:
        try:
            import time
            dur = 0.0 if _record_start_time is None else (time.time() - _record_start_time)
            print(f'Recording stopped. Duration: {dur:.1f}s')
        except Exception:
            print('Recording stopped')
    recording = False
    _record_start_time = None
    _record_frame_count = 0


def raw_geometric_states_from_normalized(n):
    """Return raw geometric states (tip above base?) without EMA/hysteresis."""
    tips = [4,8,12,16,20]
    bases = [2,6,10,14,18]
    st = []
    for t,b in zip(tips,bases):
        try:
            st.append(1 if n[t].y < n[b].y else 0)
        except Exception:
            st.append(0)
    return st


def _update_ema(dists, thumb):
    """Update exponential moving average for per-finger distances and thumb-index distance."""
    global _last_dists_ema, _last_thumb_ema
    arr = np.array(dists)
    if _last_dists_ema is None:
        _last_dists_ema = arr.copy()
        _last_thumb_ema = thumb
    else:
        _last_dists_ema = _ema_alpha * arr + (1-_ema_alpha) * _last_dists_ema
        _last_thumb_ema = _ema_alpha * thumb + (1-_ema_alpha) * _last_thumb_ema


def _reset_calibration():
    """Reset any calibration and EMA state and remove saved calibration file."""
    global finger_thresholds_on, finger_thresholds_off, ok_threshold, _last_dists_ema, _last_thumb_ema, _last_finger_states
    finger_thresholds_on = None
    finger_thresholds_off = None
    ok_threshold = 0.05
    _last_dists_ema = None
    _last_thumb_ema = None
    _last_finger_states = [0,0,0,0,0]
    try:
        if os.path.exists('calibration.json'):
            os.remove('calibration.json')
            print('Removed calibration.json')
    except Exception as e:
        print('Failed removing calibration.json', e)

# Auto-calibration running min/max (to avoid per-sign manual calibration)
_auto_min_dists = None
_auto_max_dists = None
_auto_min_thumb = None
_auto_max_thumb = None
_auto_frames = 0
_AUTO_FRAMES_N = 120  # number of frames to observe before auto-calibrating

def _maybe_auto_calibrate(dists, thumb_idx):
    """Observe per-finger min/max distances and compute thresholds after warmup."""
    global _auto_min_dists, _auto_max_dists, _auto_min_thumb, _auto_max_thumb, _auto_frames
    global finger_thresholds_on, finger_thresholds_off, ok_threshold, _last_dists_ema, _last_thumb_ema
    if dists is None:
        return
    arr = np.array(dists)
    if _auto_min_dists is None:
        _auto_min_dists = arr.copy()
        _auto_max_dists = arr.copy()
        _auto_min_thumb = thumb_idx
        _auto_max_thumb = thumb_idx
    else:
        _auto_min_dists = np.minimum(_auto_min_dists, arr)
        _auto_max_dists = np.maximum(_auto_max_dists, arr)
        _auto_min_thumb = min(_auto_min_thumb, thumb_idx)
        _auto_max_thumb = max(_auto_max_thumb, thumb_idx)
    _auto_frames += 1
    # Only set thresholds once when we have observed enough frames and thresholds not set
    if _auto_frames >= _AUTO_FRAMES_N and (finger_thresholds_on is None or finger_thresholds_off is None):
        delta = _auto_max_dists - _auto_min_dists
        delta = np.maximum(delta, 1e-6)
        finger_thresholds_on = _auto_min_dists + 0.75 * delta
        finger_thresholds_off = _auto_min_dists + 0.25 * delta
        ok_threshold = max(0.01, (_auto_min_thumb + _auto_max_thumb) / 4.0)
        try:
            _last_dists_ema = _auto_max_dists.copy()
            _last_thumb_ema = _auto_max_thumb
        except Exception:
            pass
        print('Auto-calibration complete. Thresholds set:')
        print(f'finger_thresholds_on={finger_thresholds_on.tolist()}')
        print(f'finger_thresholds_off={finger_thresholds_off.tolist()} ok_threshold={ok_threshold:.4f}')
        try:
            import json
            with open('calibration.json','w') as f:
                json.dump({'finger_thresholds_on':finger_thresholds_on.tolist(),'finger_thresholds_off':finger_thresholds_off.tolist(),'ok_threshold': ok_threshold}, f)
            print('Saved calibration.json (auto)')
        except Exception as e:
            print('Failed saving auto calibration.json', e)

# Helper: detect "OK" (thumb + index tips close)
def is_ok_sign(norm_landmarks):
    # Use EMA thumb-index if available for stability
    try:
        d = _last_thumb_ema if _last_thumb_ema is not None else ((norm_landmarks[4].x - norm_landmarks[8].x)**2 + (norm_landmarks[4].y - norm_landmarks[8].y)**2)**0.5
        return d < ok_threshold
    except Exception:
        dx = norm_landmarks[4].x - norm_landmarks[8].x
        dy = norm_landmarks[4].y - norm_landmarks[8].y
        d = (dx*dx + dy*dy)**0.5
        return d < ok_threshold

# --- Improved finger curl + probability helpers ---
def _angle_between(a, b):
    ad = a[0]*b[0] + a[1]*b[1]
    an = (a[0]*a[0] + a[1]*a[1])**0.5
    bn = (b[0]*b[0] + b[1]*b[1])**0.5
    if an == 0 or bn == 0:
        return 180.0
    v = ad / (an*bn)
    v = max(-1.0, min(1.0, v))
    import math
    return math.degrees(math.acos(v))


def finger_curl_angles_from_normalized(n):
    """Return per-finger curl angles in degrees (smaller=more straight)."""
    angles = []
    try:
        a = (n[2].x - n[3].x, n[2].y - n[3].y)
        b = (n[4].x - n[3].x, n[4].y - n[3].y)
        angles.append(_angle_between(a,b))
    except Exception:
        angles.append(180.0)
    joints = [(5,6,8),(9,10,12),(13,14,16),(17,18,20)]
    for m,p,t in joints:
        try:
            a = (n[m].x - n[p].x, n[m].y - n[p].y)
            b = (n[t].x - n[p].x, n[t].y - n[p].y)
            angles.append(_angle_between(a,b))
        except Exception:
            angles.append(180.0)
    return angles


def finger_extension_probs(norm_landmarks):
    """Combine angle-based and distance-based cues into extension probability (0..1) per finger."""
    angles = finger_curl_angles_from_normalized(norm_landmarks)
    ang_scores = [max(0.0, 1.0 - (min(a,60.0)/60.0)) for a in angles]
    try:
        dists, _ = metrics_from_normalized(norm_landmarks)
    except Exception:
        dists = [0,0,0,0,0]
    dist_scores = []
    for i, val in enumerate(dists):
        if _last_dists_ema is not None:
            v = _last_dists_ema[i]
        else:
            v = val
        if finger_thresholds_on is not None and finger_thresholds_off is not None:
            off = finger_thresholds_off[i]
            on = finger_thresholds_on[i]
            if on <= off:
                score = 1.0 if v >= on else 0.0
            else:
                score = (v - off) / (on - off)
                score = max(0.0, min(1.0, score))
        else:
            score = (v - 0.02) / (0.08 - 0.02)
            score = max(0.0, min(1.0, score))
        dist_scores.append(score)
    # Slightly favor angle more for numbers stability
    probs = [0.65*ascore + 0.35*dscore for ascore,dscore in zip(ang_scores, dist_scores)]
    states = [1 if p >= PROB_ON else 0 for p in probs]
    return probs, states


def detect_number_from_probs(probs):
    """Detect exact number 1..5 from averaged probs with scoring and tolerances."""
    if probs is None:
        return None
    # preferred exact patterns (thumb,index,middle,ring,pinky)
    number_patterns = {
        1: [[0,1,0,0,0], [1,0,0,0,0]],  # accept index OR thumb for 1
        2: [[0,1,1,0,0]],
        3: [[0,1,1,1,0]],
        4: [[0,1,1,1,1]],
        5: [[1,1,1,1,1]],
    }
    # create binary pattern at slightly lower threshold to allow margin
    pat = [1 if p >= (PROB_ON - 0.05) else 0 for p in probs]
    for n, patterns in number_patterns.items():
        for pattern in patterns:
            if pat == pattern:
                ext_idxs = [i for i,b in enumerate(pattern) if b]
                non_ext_idxs = [i for i,b in enumerate(pattern) if not b]
                ext_conf = sum(probs[i] for i in ext_idxs)/len(ext_idxs) if ext_idxs else 0.0
                non_ext_conf = sum(probs[i] for i in non_ext_idxs)/len(non_ext_idxs) if non_ext_idxs else 0.0
                # require ext_conf reasonably high and non_ext low
                if ext_conf >= PROB_ON and non_ext_conf <= 0.45:
                    return {1:'One',2:'Two',3:'Three',4:'Four',5:'Five'}[n]
    # If no exact pattern, fall back to counting with tolerance
    total = sum(1 if p >= PROB_ON else 0 for p in probs)
    if total in (1,2,3,4,5):
        return {1:'One',2:'Two',3:'Three',4:'Four',5:'Five'}[total]
    return None

# Unified sign detection from normalized landmarks (works for both Solutions and Tasks normalized landmarks)
def predict_gesture_from_lstm(landmarks_list):
    """Predict gesture using LSTM model from a sequence of hand landmarks.
    
    Args:
        landmarks_list: list of landmark sequences, each (21, 3) or Landmark objects
    
    Returns:
        (gesture_label, confidence) or (None, None) if model unavailable or buffer too small
    """
    global gesture_model, gesture_labels, _gesture_buffer_len
    
    if gesture_model is None:
        return None, None
    
    if len(landmarks_list) < _gesture_buffer_len:
        return None, None
    
    try:
        # Prepare input: convert to numpy array (seq_len, 21, 3)
        seq = np.array(landmarks_list[-_gesture_buffer_len:], dtype=np.float32)
        
        # Handle NaN imputation if needed
        if np.isnan(seq).any():
            # Forward-fill NaNs
            for i in range(seq.shape[0]):
                if np.isnan(seq[i]).any():
                    if i == 0:
                        seq[i] = 0.0
                    else:
                        seq[i] = seq[i-1]
        
        # Reshape to (1, seq_len, 63) for LSTM
        feat = seq.reshape(1, _gesture_buffer_len, -1).astype(np.float32)
        
        with torch.no_grad():
            inp = torch.from_numpy(feat).to('cpu')
            out = gesture_model(inp)
            logits = out if not isinstance(out, tuple) else out[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy().squeeze()
            
            pred_idx = int(np.argmax(probs))
            conf = float(np.max(probs))
            
            if gesture_labels and pred_idx < len(gesture_labels):
                label = gesture_labels[pred_idx]
            else:
                label = f'Gesture_{pred_idx}'
            
            return label, conf
    except Exception as e:
        if debug_mode:
            print(f"Gesture prediction error: {e}")
        return None, None


def detect_sign_from_normalized(norm_landmarks):
    """Improved sign detection that prefers numeric patterns when confident,
    and uses stricter heuristics for named-word signs to avoid false positives."""
    global PROB_ON, PROB_HIGH, PROB_LOW

    try:
        probs, s = finger_extension_probs(norm_landmarks)
    except Exception:
        s = finger_states_from_normalized(norm_landmarks)
        probs = None
    # also compute raw geometric states (tip.y < base.y) as a robust fallback
    try:
        raw_s = finger_states_from_normalized(norm_landmarks)
    except Exception:
        raw_s = s

    # If we have continuous probs, use them for robust number detection first
    if probs is not None:
        # Open-hand priority: if majority of fingers look extended, prefer Open Hand
        try:
            strong = sum(1 for p in probs if p >= OPEN_PRIOR_PROB)
            if strong >= OPEN_PRIOR_COUNT:
                return 'Open Hand'
        except Exception:
            pass
        # Binary pattern from probs
        pat = [1 if p >= PROB_ON else 0 for p in probs]
        # Number patterns (index=0..4 -> thumb..pinky)
        number_map = {
            1: [0,1,0,0,0],
            2: [0,1,1,0,0],
            3: [0,1,1,1,0],
            4: [0,1,1,1,1],
            5: [1,1,1,1,1],
        }
        for n, pattern in number_map.items():
            if pat == pattern:
                # ensure confidence for extended fingers is high
                ext_idxs = [i for i,bit in enumerate(pattern) if bit]
                non_ext_idxs = [i for i,bit in enumerate(pattern) if not bit]
                if ext_idxs:
                    ext_conf = sum(probs[i] for i in ext_idxs) / len(ext_idxs)
                else:
                    ext_conf = 0.0
                non_ext_conf = sum(probs[i] for i in non_ext_idxs) / len(non_ext_idxs)
                if ext_conf >= PROB_ON and non_ext_conf <= 0.5:
                    return {1:'One',2:'Two',3:'Three',4:'Four',5:'Five'}[n]
        # Fallback: if total extended count matches a number and probs pass thresholds
        total = sum([1 if p >= PROB_ON else 0 for p in probs])
        if total in (1,2,3,4,5):
            return {1:'One',2:'Two',3:'Three',4:'Four',5:'Five'}[total]

    # Word signs: require higher confidence to avoid clashing with numbers
    # OK: thumb-index close and middle/ring/pinky not strongly extended
    try:
        if is_ok_sign(norm_landmarks):
            # ensure other fingers aren't strongly extended
            try:
                _, probs_check = finger_extension_probs(norm_landmarks)
                if probs_check:
                    # available, so check others
                    pvec, _ = finger_extension_probs(norm_landmarks)
                    if pvec[2] < PROB_HIGH and pvec[3] < PROB_HIGH and pvec[4] < PROB_HIGH:
                        return 'OK'
                else:
                    return 'OK'
            except Exception:
                return 'OK'
    except Exception:
        pass

    # Thumbs Up: require thumb extended strongly and others mostly off and vertical orientation
    try:
        # thumb extension prob
        pthumb = (finger_extension_probs(norm_landmarks)[0][0]) if finger_extension_probs(norm_landmarks) else 0.0
        others = finger_extension_probs(norm_landmarks)[0][1:]
        if pthumb >= PROB_HIGH and all(o <= PROB_LOW for o in others):
            # orientation: thumb tip above wrist (y smaller) in normalized coords
            try:
                wrist_y = norm_landmarks[0].y
                thumb_y = norm_landmarks[4].y
                if thumb_y < wrist_y:
                    return 'Thumbs Up'
            except Exception:
                return 'Thumbs Up'
    except Exception:
        pass

    # Fist: require both low continuous probs AND zero discrete AND geometric states to avoid false positives
    try:
        if probs is not None and max(probs) <= 0.30 and sum(s) == 0 and sum(raw_s) == 0:
            return 'Fist'
    except Exception:
        if sum(s) == 0 and sum(raw_s) == 0:
            return 'Fist'

    # Peace: index + middle high, others low
    try:
        if probs is not None:
            if probs[1] >= PROB_ON and probs[2] >= PROB_ON and probs[0] <= PROB_LOW and probs[3] <= PROB_LOW and probs[4] <= PROB_LOW:
                return 'Peace'
    except Exception:
        if s[1] == 1 and s[2] == 1 and s[0] == 0:
            return 'Peace'

    # Open hand
    try:
        if probs is not None and all(p >= PROB_ON for p in probs):
            return 'Open Hand'
    except Exception:
        if sum(s) == 5:
            return 'Open Hand'

    # Fallback numeric detection based on raw states
    total = sum(s)
    if total in (1,2,3,4,5):
        return {1:'One',2:'Two',3:'Three',4:'Four',5:'Five'}[total]
    return None
# UI helpers

def draw_caption(img, text, scale):
    h,w = img.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX
    th = cv2.getTextSize(text, font, scale, 2)[0][1]
    pad = 20
    box_w = cv2.getTextSize(text, font, scale, 2)[0][0] + pad*2
    x1 = (w-box_w)//2
    y1 = h - th - pad - 30
    overlay = img.copy()
    cv2.rectangle(overlay, (x1,y1), (x1+box_w, y1+th+pad), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
    cv2.putText(img, text, (x1+pad, y1+th), font, scale, (255,255,255), 2, cv2.LINE_AA)

cv2.namedWindow('Hand Gesture Recognition', cv2.WINDOW_NORMAL)
cv2.setWindowProperty('Hand Gesture Recognition', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.setMouseCallback('Hand Gesture Recognition', mouse_callback)

while running:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    h,w = frame.shape[:2]

    # Draw top-right UI buttons (Quit, Record, Settings)
    buttons.clear()
    btn_w, btn_h = 140, 36
    margin = 10
    bx2 = w - margin
    bx1 = bx2 - btn_w
    by1 = margin
    # Settings stays at far right; place Record left of Settings and Quit left of Record
    rec_x2 = bx1 - margin
    rec_x1 = rec_x2 - btn_w
    qx2 = rec_x1 - margin
    qx1 = qx2 - btn_w
    draw_button(frame, 'quit', 'Quit', (qx1, by1, qx2, by1+btn_h), color=(60,10,10))
    rec_color = (0,0,200) if recording else (60,60,60)
    draw_button(frame, 'record', 'REC Video', (rec_x1, by1, rec_x2, by1+btn_h), color=rec_color)
    draw_button(frame, 'settings', 'Settings', (bx1,by1,bx2,by1+btn_h))
    if settings_shown:
        sy = by1 + btn_h + margin
        draw_button(frame, 'size_minus', '-', (bx1, sy, bx1+45, sy+btn_h))
        draw_button(frame, 'size_plus', '+', (bx2-45, sy, bx2, sy+btn_h))
        # Debug toggle
        draw_button(frame, 'toggle_debug', 'Debug ON' if debug_mode else 'Debug OFF', (bx1+50, sy, bx2-50, sy+btn_h))
        # Test Mode toggle (tip/base lines & distances)
        draw_button(frame, 'toggle_test', 'Test ON' if test_mode else 'Test OFF', (bx1+50, sy+btn_h+8, bx2-50, sy+btn_h+8+btn_h))
        # Calibration: two-step (Open hand then Fist)
        draw_button(frame, 'calibrate', 'Calibrate', (bx1+50, sy+btn_h*2+16, bx2-50, sy+btn_h*2+16+btn_h))
        draw_button(frame, 'reset_calib', 'Reset Calib', (bx1+50, sy+btn_h*3+20, bx2-50, sy+btn_h*3+20+btn_h))
        # Dataset tools
        draw_button(frame, 'hand_mapper', 'Hand Mapper', (bx1+50, sy+btn_h*4+24, bx2-50, sy+btn_h*4+24+btn_h), color=(100,100,0))
        draw_button(frame, 'assign_left', 'Assign L', (bx1+50, sy+btn_h*5+28, bx1+50+70, sy+btn_h*5+28+btn_h), color=(0,120,120))
        draw_button(frame, 'assign_right', 'Assign R', (bx1+50+80, sy+btn_h*5+28, bx1+50+150, sy+btn_h*5+28+btn_h), color=(120,80,0))
        draw_button(frame, 'dataset', 'View Dataset', (bx1+50, sy+btn_h*5+28, bx2-50, sy+btn_h*5+28+btn_h), color=(0,100,100))


    # handle record toggle requests (mouse callback can't start writer directly)
    if record_toggle_request:
        if _record_toggle_state:
            _start_recording(frame, w, h)
        else:
            _stop_recording()
        record_toggle_request = False

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    caption = 'No Hand'
    left_caption = None
    right_caption = None
    # increment frame counter for auto-collection spacing
    _frame_counter += 1

    # initialize candidate every frame
    caption_candidate = 'No Hand'
    
    # Detect faces
    face_results = None
    if face_detector is not None:
        try:
            face_results = face_detector.process(rgb)
            draw_face_detection(frame, face_results)
        except Exception as e:
            pass

    if USE_SOLUTIONS:
        res = hands.process(rgb)
        if res and res.multi_hand_landmarks:
            if len(res.multi_hand_landmarks)==1:
                lm = res.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)
                
                # Check if hand is near face (apply smoothing to avoid jitter)
                raw_near = detect_hand_near_face(lm.landmark, face_results, w, h)
                hand_near_face = update_hand_near_face_state(raw_near)
                if hand_near_face:
                    cv2.putText(frame, 'HAND NEAR FACE!', (10, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 255), 2)
                
                # Update gesture buffer for LSTM prediction
                try:
                    _gesture_buffer.append(np.array([
                        [p.x, p.y, p.z] for p in lm.landmark
                    ], dtype=np.float32))
                    if len(_gesture_buffer) > _gesture_buffer_len:
                        _gesture_buffer.pop(0)
                except Exception:
                    pass
                
                # update EMA distances for more stable finger-state detection
                try:
                    dists, thumb_idx = metrics_from_normalized(lm.landmark)
                    _update_ema(dists, thumb_idx)
                except Exception:
                    dists, thumb_idx = None, None
                # Update auto-calibration observations (non-intrusive)
                try:
                    _maybe_auto_calibrate(dists, thumb_idx)
                except Exception:
                    pass
                # compute per-finger probs and append to temporal buffer
                try:
                    probs, s = finger_extension_probs(lm.landmark)
                    _probs_buffer.append(probs)
                except Exception:
                    probs, s = None, finger_states(lm)
                # compute averaged probs if buffer has enough
                avg_probs = None
                if len(_probs_buffer) >= _PROB_AVG_MIN:
                    try:
                        avg_probs = np.mean(np.stack(list(_probs_buffer), axis=0), axis=0)
                    except Exception:
                        avg_probs = None
                
                # Try LSTM gesture prediction first if model is loaded
                gesture_pred = None
                gesture_conf = None
                # DISABLED: Using centroid classifier only for now
                if False and gesture_model is not None and len(_gesture_buffer) >= _gesture_buffer_len:
                    gesture_pred, gesture_conf = predict_gesture_from_lstm(_gesture_buffer)
                
                # If classifier trained, try centroid classification first
                if gesture_pred is None:  # Only use heuristic if LSTM didn't predict
                    classifier_label, classifier_dist = _classify_by_centroid(lm.landmark)
                    if debug_mode:
                        print(f"DEBUG: Centroid classification result: label={classifier_label}, dist={classifier_dist}")
                    if classifier_label is not None:
                        _sign_history.append(classifier_label)
                        if len(_sign_history) >= _NUMBER_STABLE and all(x == classifier_label for x in list(_sign_history)[-_NUMBER_STABLE:]):
                            caption_candidate = classifier_label
                            if test_mode:
                                _current_caption = caption_candidate
                        else:
                            caption_candidate = f'Candidate: {classifier_label} ({classifier_dist:.2f})'
                    else:
                        # try to detect a stable number using averaged probs
                        num_label = detect_number_from_probs(avg_probs) if avg_probs is not None else None
                        if num_label is not None:
                            _sign_history.append(num_label)
                            if len(_sign_history) >= _NUMBER_STABLE and all(x == num_label for x in list(_sign_history)[-_NUMBER_STABLE:]):
                                caption_candidate = num_label
                                if test_mode:
                                    _current_caption = caption_candidate
                            else:
                                # provisional candidate shown in Test Mode
                                caption_candidate = f'Candidate: {num_label}'
                        else:
                            _sign_history.append(None)
                            # fallback to word-detection but ignore numeric words unless stable
                            sign = detect_sign_from_normalized(lm.landmark)
                            if sign in ('One','Two','Three','Four','Five'):
                                caption_candidate = f'Gesture: {sum(s)} fingers'
                            else:
                                caption_candidate = sign if sign else f'Gesture: {sum(s)} fingers'
                # Auto-collect high-confidence samples (avg_probs used as feature)
                try:
                    hc_label = None
                    # compute raw geometric states for robust checks
                    raw_s = raw_geometric_states_from_normalized(lm.landmark)
                    if avg_probs is not None:
                        # Open: all probs high
                        if all(p >= 0.8 for p in avg_probs):
                            hc_label = 'Open Hand'
                        # Fist: all low (use conservative max threshold)
                        elif max(avg_probs) <= FIST_MAX_PROB and sum(s) == 0 and sum(raw_s) == 0:
                            hc_label = 'Fist'
                        else:
                            # prefer Open if many fingers are high
                            total_ext = sum(1 if p >= NUM_EXT_HIGH else 0 for p in avg_probs)
                            if total_ext >= 3:
                                hc_label = 'Open Hand'
                            else:
                                # numeric labels: require high confidence on the expected extended fingers
                                num_label = detect_number_from_probs(avg_probs)
                                if num_label is not None:
                                    pattern_map = {'One':[0,1,0,0,0],'Two':[0,1,1,0,0],'Three':[0,1,1,1,0],'Four':[0,1,1,1,1],'Five':[1,1,1,1,1]}
                                    pat = pattern_map.get(num_label)
                                    if pat:
                                        ext_idxs = [i for i,b in enumerate(pat) if b]
                                        if ext_idxs:
                                            ext_conf = sum(avg_probs[i] for i in ext_idxs)/len(ext_idxs)
                                            if ext_conf >= NUM_EXT_HIGH:
                                                hc_label = num_label
                        # thumbs/peace checks
                        try:
                            pvec = avg_probs
                            if pvec[0] >= PROB_HIGH and all(o <= PROB_LOW for o in pvec[1:]):
                                hc_label = 'Thumbs Up'
                            if pvec[1] >= PROB_HIGH and pvec[2] >= PROB_HIGH and pvec[0] <= PROB_LOW and pvec[3] <= PROB_LOW and pvec[4] <= PROB_LOW:
                                hc_label = 'Peace'
                        except Exception:
                            pass
                    if _AUTO_COLLECTION_ENABLED and hc_label and (_frame_counter % AUTO_COLLECT_SKIP == 0):
                        # Use landmark-based features for auto-collection (63-dim)
                        feat = extract_landmark_features(lm.landmark)
                        if feat is not None:
                            if hc_label == 'Open Hand':
                                # require slightly lower open collect threshold so we get more Open samples
                                if all(p >= AUTO_COLLECT_OPEN_PROB for p in avg_probs):
                                    _maybe_collect_auto(hc_label, feat)
                            else:
                                _maybe_collect_auto(hc_label, feat)
                except Exception:
                    pass
                if test_mode:
                    _current_caption = caption_candidate
            else:
                l1 = res.multi_hand_landmarks[0]
                l2 = res.multi_hand_landmarks[1]
                mp_draw.draw_landmarks(frame, l1, mp_hands.HAND_CONNECTIONS)
                mp_draw.draw_landmarks(frame, l2, mp_hands.HAND_CONNECTIONS)
                s1 = finger_states(l1)
                s2 = finger_states(l2)
                c1 = hand_center_px(l1.landmark, w, h)
                c2 = hand_center_px(l2.landmark, w, h)
                two = detect_two_hand_gesture(s1, s2, c1, c2, w, h)
                if two:
                    caption_candidate = two
                    if test_mode:
                        _current_caption = caption_candidate
                else:
                    left_caption = detect_sign_from_normalized(l1.landmark) or f'{sum(s1)}'
                    right_caption = detect_sign_from_normalized(l2.landmark) or f'{sum(s2)}'
                    caption_candidate = f'L:{left_caption} | R:{right_caption}'
                    if test_mode:
                        _current_caption = caption_candidate

    elif landmarker is not None:
        # Tasks-based detection (requires 'hand_landmarker.task' model)
        try:
            # Use the 'core.image' helper if available in this mediapipe build
            mp_img = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb)
            import time
            detection = landmarker.detect_for_video(mp_img, int(time.time()*1000))
        except Exception as e:
            print(f"Tasks detect_for_video raised: {e}")
            try:
                mp_img = mp_image.Image.create_from_array(rgb)
                detection = landmarker.detect(mp_img)
            except Exception as e2:
                print(f"Tasks detect fallback raised: {e2}")
                detection = None

        # Helpful debug prints when hands not found
        if debug_mode:
            print(f"DEBUG: detection={'present' if detection else 'None'}; type={type(detection)}")
            if detection:
                try:
                    print(f"DEBUG: attrs={dir(detection)}")
                    print(f"DEBUG: hand_landmarks count={len(getattr(detection, 'hand_landmarks', []))}")
                except Exception as _:
                    pass

        # (Debug overlay removed: no visible frame summary)

        if detection and getattr(detection, 'hand_landmarks', None):
            if len(detection.hand_landmarks) == 1:
                lm = detection.hand_landmarks[0]
                for p in lm:
                    cv2.circle(frame, (int(p.x*w), int(p.y*h)), 2, (0,255,0), -1)
                
                # Update gesture buffer for LSTM prediction
                try:
                    _gesture_buffer.append(np.array([
                        [p.x, p.y, p.z] for p in lm
                    ], dtype=np.float32))
                    if len(_gesture_buffer) > _gesture_buffer_len:
                        _gesture_buffer.pop(0)
                except Exception:
                    pass
                
                # update EMA distances for more stable finger-state detection
                try:
                    dists, thumb_idx = metrics_from_normalized(lm)
                    _update_ema(dists, thumb_idx)
                except Exception:
                    dists, thumb_idx = None, None
                # Update auto-calibration observations (non-intrusive)
                try:
                    _maybe_auto_calibrate(dists, thumb_idx)
                except Exception:
                    pass
                # compute per-finger probs and append to temporal buffer
                try:
                    probs, s = finger_extension_probs(lm)
                    _probs_buffer.append(probs)
                except Exception:
                    probs, s = None, finger_states_from_normalized(lm)
                avg_probs = None
                if len(_probs_buffer) >= _PROB_AVG_MIN:
                    try:
                        avg_probs = np.mean(np.stack(list(_probs_buffer), axis=0), axis=0)
                    except Exception:
                        avg_probs = None
                
                # Try LSTM gesture prediction first if model is loaded
                gesture_pred = None
                gesture_conf = None
                # DISABLED: Using centroid classifier only for now
                if False and gesture_model is not None and len(_gesture_buffer) >= _gesture_buffer_len:
                    gesture_pred, gesture_conf = predict_gesture_from_lstm(_gesture_buffer)
                
                # try classifier centroids first if trained
                if gesture_pred is None:  # Only use heuristic if LSTM didn't predict
                    classifier_label, classifier_dist = _classify_by_centroid(lm)
                    if debug_mode:
                        print(f"DEBUG: Centroid classification result: label={classifier_label}, dist={classifier_dist}")
                    if classifier_label is not None:
                        _sign_history.append(classifier_label)
                        if len(_sign_history) >= _NUMBER_STABLE and all(x == classifier_label for x in list(_sign_history)[-_NUMBER_STABLE:]):
                            caption_candidate = classifier_label
                            if test_mode:
                                _current_caption = caption_candidate
                        else:
                            caption_candidate = f'Candidate: {classifier_label} ({classifier_dist:.2f})'
                    else:
                        num_label = detect_number_from_probs(avg_probs) if avg_probs is not None else None
                        if num_label is not None:
                            _sign_history.append(num_label)
                            if len(_sign_history) >= _NUMBER_STABLE and all(x == num_label for x in list(_sign_history)[-_NUMBER_STABLE:]):
                                caption_candidate = num_label
                                if test_mode:
                                    _current_caption = caption_candidate
                            else:
                                caption_candidate = f'Candidate: {num_label}'
                        else:
                            _sign_history.append(None)
                            sign = detect_sign_from_normalized(lm)
                            if sign in ('One','Two','Three','Four','Five'):
                                caption_candidate = f'Gesture: {sum(s)} fingers'
                            else:
                                caption_candidate = sign if sign else f'Gesture: {sum(s)} fingers'
                if test_mode:
                    _current_caption = caption_candidate
            else:
                l1 = detection.hand_landmarks[0]
                l2 = detection.hand_landmarks[1]
                for p in l1:
                    cv2.circle(frame, (int(p.x*w), int(p.y*h)), 2, (0,255,0), -1)
                for p in l2:
                    cv2.circle(frame, (int(p.x*w), int(p.y*h)), 2, (255,128,0), -1)
                s1 = finger_states_from_normalized(l1)
                s2 = finger_states_from_normalized(l2)
                c1 = hand_center_px(l1, w, h)
                c2 = hand_center_px(l2, w, h)
                two = detect_two_hand_gesture(s1, s2, c1, c2, w, h)
                if two:
                    caption_candidate = two
                    if test_mode:
                        _current_caption = caption_candidate
                else:
                    left_caption = detect_sign_from_normalized(l1) or f'{sum(s1)}'
                    right_caption = detect_sign_from_normalized(l2) or f'{sum(s2)}'
                    caption_candidate = f'L:{left_caption} | R:{right_caption}'
                    if test_mode:
                        _current_caption = caption_candidate

    # simple hand count for debug
    hand_count = 0
    if USE_SOLUTIONS:
        if res and getattr(res, 'multi_hand_landmarks', None):
            hand_count = len(res.multi_hand_landmarks)
    elif landmarker is not None:
        if detection and getattr(detection, 'hand_landmarks', None):
            hand_count = len(detection.hand_landmarks)

    if debug_mode and hand_count != _debug_last_hand_count:
        print(f"Debug: hand_count={hand_count}")
        _debug_last_hand_count = hand_count

    # Calibration sampling logic
    if calibration_stage in (1,2):
        # need at least one hand to sample
        if USE_SOLUTIONS and res and getattr(res, 'multi_hand_landmarks', None):
            lm = res.multi_hand_landmarks[0].landmark
            dists, thumb_idx = metrics_from_normalized(lm)
        elif landmarker is not None and detection and getattr(detection, 'hand_landmarks', None):
            lm = detection.hand_landmarks[0]
            dists, thumb_idx = metrics_from_normalized(lm)
        else:
            dists, thumb_idx = None, None

        if dists is not None:
            if calibration_stage == 1:
                _calib_open_samples.append((dists, thumb_idx))
                left = max(0, _CALIB_FRAMES - len(_calib_open_samples))
                cv2.putText(frame, f'Calib: Open - frames left: {left}', (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2)
                if len(_calib_open_samples) >= _CALIB_FRAMES:
                    calibration_stage = 2
                    print('Open-hand samples captured. Now SHOW A FIST for calibration')
            elif calibration_stage == 2:
                _calib_closed_samples.append((dists, thumb_idx))
                left = max(0, _CALIB_FRAMES - len(_calib_closed_samples))
                cv2.putText(frame, f'Calib: Fist - frames left: {left}', (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2)
                if len(_calib_closed_samples) >= _CALIB_FRAMES:
                    # compute thresholds
                    open_arr = np.array([s for s,_ in _calib_open_samples])
                    closed_arr = np.array([s for s,_ in _calib_closed_samples])
                    open_mean = open_arr.mean(axis=0)
                    closed_mean = closed_arr.mean(axis=0)
                    # compute hysteresis thresholds between open and closed
                    delta = open_mean - closed_mean
                    finger_thresholds_on = closed_mean + 0.6 * delta
                    finger_thresholds_off = closed_mean + 0.4 * delta
                    # thumb-index threshold: use a small fraction of the range
                    open_thumb = np.array([t for _,t in _calib_open_samples]).mean()
                    closed_thumb = np.array([t for _,t in _calib_closed_samples]).mean()
                    ok_threshold = max(0.01, (closed_thumb + open_thumb) / 4.0)
                    calibration_stage = 3
                    # seed EMA to the open_mean to avoid jumpy first readings
                    try:
                        _last_dists_ema = open_mean.copy()
                        _last_thumb_ema = open_thumb
                    except Exception:
                        pass
                    print('Calibration complete. Thresholds set:')
                    print(f'finger_thresholds_on={finger_thresholds_on.tolist()}')
                    print(f'finger_thresholds_off={finger_thresholds_off.tolist()} ok_threshold={ok_threshold:.4f}')
                    # persist to file
                    try:
                        import json
                        with open('calibration.json','w') as f:
                            json.dump({'finger_thresholds_on':finger_thresholds_on.tolist(), 'finger_thresholds_off': finger_thresholds_off.tolist(), 'ok_threshold': ok_threshold}, f)
                        print('Saved calibration.json')
                    except Exception as se:
                        print('Failed saving calibration file:', se)
        else:
            cv2.putText(frame, 'Calib: show hand in center', (10,90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2)

    # Debug overlay removed (no visible debug UI)

    # If Test Mode enabled (and Debug not), draw test overlays so user can tune thresholds
    if test_mode and not debug_mode:
        if USE_SOLUTIONS:
            if res and res.multi_hand_landmarks:
                for hi, lm in enumerate(res.multi_hand_landmarks):
                    info = draw_test_overlay_solutions(frame, lm, w, h)
                    wx,wy = hand_center_px(lm.landmark, w, h)
                    cv2.putText(frame, f'dists:{[round(x,3) for x in info]}', (wx+10,wy+30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,0), 1)
        elif landmarker is not None:
            if detection and getattr(detection, 'hand_landmarks', None):
                for hi, lm in enumerate(detection.hand_landmarks):
                    info = draw_test_overlay_tasks(frame, lm, w, h)
                    wx,wy = hand_center_px(lm, w, h)
                    cv2.putText(frame, f'dists:{[round(x,3) for x in info]}', (wx+10,wy+30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,0), 1)

    # Apply simple smoothing for caption updates
    candidate = caption_candidate if 'caption_candidate' in locals() else 'No Hand'

    # Debug overlay: when a Fist candidate appears, show per-finger averaged probs,
    # prob-derived binary states and raw geometric states to help diagnose mislabels
    # Auto-samples & classifier info overlay
    try:
        # Only show these overlays in debug mode to avoid cluttering the UI
        if debug_mode:
            if _auto_samples:
                counts = ', '.join(f'{k}:{len(v)}' for k,v in _auto_samples.items())
                cv2.putText(frame, f'AutoSamples: {counts}', (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
            if _classifier:
                # Show up to first 8 labels to avoid overflowing the frame
                labels = list(_classifier.keys())
                lbl_str = ','.join(labels[:8]) + (',...' if len(labels) > 8 else '')
                cv2.putText(frame, f'Classifier labels: {lbl_str}', (10, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
    except Exception:
        pass
    if 'Fist' in str(candidate):
        try:
            # prefer averaged probs if available
            probs_dbg = None
            if 'avg_probs' in locals() and avg_probs is not None:
                probs_dbg = avg_probs
            elif 'probs' in locals() and probs is not None:
                probs_dbg = probs
            ptxt = f"probs:{[round(float(x),2) for x in (probs_dbg if probs_dbg is not None else [])]}"
        except Exception:
            ptxt = 'probs:None'
        try:
            s_txt = f"states:{(s if 's' in locals() else [])}"
        except Exception:
            s_txt = 'states:None'
        try:
            raw_txt = f"raw:{(raw_s if 'raw_s' in locals() else [])}"
        except Exception:
            raw_txt = 'raw:None'
        # draw a semi-opaque box for readability
        oy = 170
        cv2.rectangle(frame, (8, oy-18), (w-8, oy+60), (0,0,0), -1)
        cv2.putText(frame, 'DEBUG (Fist Candidate):', (12, oy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,200), 2, cv2.LINE_AA)
        cv2.putText(frame, ptxt, (12, oy+22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1, cv2.LINE_AA)
        cv2.putText(frame, s_txt, (12, oy+42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1, cv2.LINE_AA)
        cv2.putText(frame, raw_txt, (12, oy+62), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,0), 1, cv2.LINE_AA)

    if candidate != _last_candidate:
        _last_candidate = candidate
        _candidate_count = 1
    else:
        _candidate_count += 1
    if _candidate_count >= _STABLE_THRESHOLD:
        _current_caption = candidate

    # Show candidate + current captions for debugging
    cv2.putText(frame, f'Candidate: {candidate}', (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,255), 2)
    cv2.putText(frame, f'Current: {_current_caption}', (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2)

    if calibration_stage == 3:
        cv2.putText(frame, 'Calibrated', (10,160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2)

    draw_caption(frame, _current_caption, caption_scale)
    # Write frame to recorder if active; show elapsed recording time
    try:
        if recording and _record_writer is not None:
            _record_writer.write(frame)
            _record_frame_count += 1
            try:
                import time
                if _record_start_time is not None:
                    elapsed = int(time.time() - _record_start_time)
                    mm = elapsed // 60
                    ss = elapsed % 60
                    cv2.putText(frame, f'REC {mm:02d}:{ss:02d}', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(frame, 'REC 00:00', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2, cv2.LINE_AA)
            except Exception:
                pass
    except Exception:
        pass

    cv2.imshow('Hand Gesture Recognition', frame)
    k = cv2.waitKey(1) & 0xff
    if k==ord('r'):
        # keyboard toggle for recording
        if not recording:
            _start_recording(frame, w, h)
        else:
            _stop_recording()
    if k==27 or k==ord('q'):
        break

try:
    if recording:
        _stop_recording()
except Exception:
    pass
cap.release()
cv2.destroyAllWindows()
