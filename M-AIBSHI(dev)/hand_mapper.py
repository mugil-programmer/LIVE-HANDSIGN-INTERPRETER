import os
import sys
import cv2
import json
import mediapipe as mp
import numpy as np
from pathlib import Path
from datetime import datetime

# MediaPipe setup - try Solutions first, fall back to Tasks
try:
    mp_hands = mp.solutions.hands
    mp_face = mp.solutions.face_detection
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5
    )
    face_detector = mp_face.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.3
    )
    print("Using MediaPipe Solutions API")
except AttributeError:
    print("MediaPipe Solutions not available, trying Tasks API...")
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.vision import hand_landmarker
    from mediapipe.tasks.python.core import base_options as base_options_lib
    
    model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
    if os.path.exists(model_path):
        options = hand_landmarker.HandLandmarkerOptions(
            base_options=base_options_lib.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2
        )
        hands = hand_landmarker.HandLandmarker.create_from_options(options)
        print(f"Using Tasks HandLandmarker from {model_path}")
    else:
        raise Exception("hand_landmarker.task model not found")
    
    # Face detection via Solutions (simpler for image processing)
    try:
        mp_face = mp.solutions.face_detection
        face_detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.3)
    except:
        face_detector = None
        print("Face detection not available")

INPUT_DIR = 'hand_sign_samples'
OUTPUT_DIR = 'hand_sign_mapped'
DATASET_FILE = 'hand_sign_dataset.json'

def ensure_dirs():
    """Create output directories if they don't exist."""
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_dataset():
    """Load existing dataset or create new one."""
    if os.path.exists(DATASET_FILE):
        with open(DATASET_FILE, 'r') as f:
            return json.load(f)
    return {'images': []}

def save_dataset(data):
    """Save dataset to JSON file."""
    with open(DATASET_FILE, 'w') as f:
        json.dump(data, f, indent=2)
    print(f'Dataset saved to {DATASET_FILE}')

def draw_hand_landmarks(image, hand_landmarks):
    """Draw hand landmarks and connections on image."""
    h, w, c = image.shape
    
    # Draw connections
    if hand_landmarks:
        # For Solutions API
        if hasattr(hand_landmarks, 'landmark'):
            lm_list = hand_landmarks.landmark
        else:
            # For Tasks API
            lm_list = hand_landmarks
        
        # Draw connections using standard MediaPipe hand connections
        connections = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                      (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
                      (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17), (17, 3)]
        
        for start, end in connections:
            if start < len(lm_list) and end < len(lm_list):
                x_start = int(lm_list[start].x * w)
                y_start = int(lm_list[start].y * h)
                x_end = int(lm_list[end].x * w)
                y_end = int(lm_list[end].y * h)
                cv2.line(image, (x_start, y_start), (x_end, y_end), (0, 255, 0), 2)
        
        # Draw landmarks
        for lm in lm_list:
            x = int(lm.x * w)
            y = int(lm.y * h)
            cv2.circle(image, (x, y), 4, (255, 0, 0), -1)
    
    return image

def draw_face_detection(image, detections):
    """Draw face bounding boxes on image."""
    h, w, c = image.shape
    
    if detections:
        for detection in detections.detections:
            # Get bounding box
            bbox = detection.location_data.relative_bounding_box
            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)
            
            # Draw box and label
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(image, 'Face', (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return image

def extract_landmark_data(hand_landmarks):
    """Extract normalized landmark positions from either Solutions or Tasks API."""
    landmarks = []
    
    # Handle both Solutions (has .landmark attribute) and Tasks (is a list) APIs
    if hasattr(hand_landmarks, 'landmark'):
        lm_list = hand_landmarks.landmark
    else:
        lm_list = hand_landmarks
    
    for lm in lm_list:
        landmarks.append({
            'x': round(lm.x, 4),
            'y': round(lm.y, 4),
            'z': round(getattr(lm, 'z', 0.0), 4)  # z might not exist in all APIs
        })
    return landmarks

def get_hand_center(hand_landmarks, w, h):
    """Calculate hand center position (normalized 0-1)."""
    # Handle both Solutions and Tasks APIs
    if hasattr(hand_landmarks, 'landmark'):
        lm_list = hand_landmarks.landmark
    else:
        lm_list = hand_landmarks
    
    xs = [lm.x for lm in lm_list]
    ys = [lm.y for lm in lm_list]
    center_x = np.mean(xs)
    center_y = np.mean(ys)
    return {'x': round(center_x, 4), 'y': round(center_y, 4)}

def extract_face_data(detections, w, h):
    """Extract face bounding box and position data."""
    faces = []
    if detections:
        for detection in detections.detections:
            bbox = detection.location_data.relative_bounding_box
            face_info = {
                'bbox': {
                    'xmin': round(bbox.xmin, 4),
                    'ymin': round(bbox.ymin, 4),
                    'width': round(bbox.width, 4),
                    'height': round(bbox.height, 4)
                },
                'center': {
                    'x': round(bbox.xmin + bbox.width/2, 4),
                    'y': round(bbox.ymin + bbox.height/2, 4)
                },
                'confidence': round(detection.score[0], 4) if detection.score else 0.0
            }
            faces.append(face_info)
    return faces

def check_hand_near_face(hand_center, face_data, proximity_threshold=0.15):
    """
    Check if hand is near face. Returns proximity info.
    proximity_threshold: normalized distance (0-1 scale)
    """
    if not face_data:
        return {'near_face': False, 'distance': None}
    
    face_center = face_data[0]['center']  # Use first detected face
    dist = np.sqrt(
        (hand_center['x'] - face_center['x'])**2 + 
        (hand_center['y'] - face_center['y'])**2
    )
    
    return {
        'near_face': dist < proximity_threshold,
        'distance': round(dist, 4),
        'proximity_level': 'very_close' if dist < 0.1 else 'close' if dist < proximity_threshold else 'far'
    }

def process_image(image_path, gesture_name=None):
    """
    Process single image: detect landmarks, faces, draw, save, and record metadata.
    
    Args:
        image_path: path to input image
        gesture_name: optional label for the hand gesture (e.g., 'thumbs_up', 'peace')
    
    Returns:
        dict with image metadata or None if no hands detected
    """
    if not os.path.exists(image_path):
        print(f'Error: Image not found: {image_path}')
        return None
    
    img = cv2.imread(image_path)
    if img is None:
        print(f'Error: Could not read image: {image_path}')
        return None
    
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, c = img.shape
    
    metadata = {
        'image_name': os.path.basename(image_path),
        'timestamp': datetime.now().isoformat(),
        'gesture_label': gesture_name or 'unlabeled',
        'image_size': {'width': w, 'height': h},
        'hands_detected': 0,
        'faces_detected': 0,
        'hands': [],
        'faces': []
    }
    
    # Detect hands
    hand_results = None
    if hasattr(hands, 'process'):
        # Solutions API
        hand_results = hands.process(rgb)
        hand_landmarks_list = hand_results.multi_hand_landmarks if hand_results and hand_results.multi_hand_landmarks else None
    else:
        # Tasks API - need to wrap image
        try:
            from mediapipe.tasks.python.vision.core import image as mp_image
            mp_img = mp_image.Image(image_format=mp_image.ImageFormat.SRGB, data=rgb)
            hand_results = hands.detect(mp_img)
            hand_landmarks_list = hand_results.hand_landmarks if hand_results and hand_results.hand_landmarks else None
        except Exception as e:
            print(f"Hand detection error: {e}")
            hand_landmarks_list = None
    
    # Detect faces
    face_results = None
    if face_detector is not None:
        try:
            face_results = face_detector.process(rgb)
        except Exception:
            pass
    
    # Process face detections
    if face_results and hasattr(face_results, 'detections') and face_results.detections:
        metadata['faces_detected'] = len(face_results.detections)
        metadata['faces'] = extract_face_data(face_results.detections, w, h)
        draw_face_detection(img, face_results)
    
    # Process hand detections
    if hand_landmarks_list:
        metadata['hands_detected'] = len(hand_landmarks_list)
        
        for i, hand_lm in enumerate(hand_landmarks_list):
            hand_center = get_hand_center(hand_lm, w, h)
            proximity = check_hand_near_face(hand_center, metadata['faces'])
            
            hand_data = {
                'hand_index': i,
                'position': hand_center,
                'landmarks': extract_landmark_data(hand_lm),
                'hand_face_relation': proximity
            }
            metadata['hands'].append(hand_data)
            
            # Draw on the image
            draw_hand_landmarks(img, hand_lm)
    
    # Save annotated image
    output_path = os.path.join(OUTPUT_DIR, f'mapped_{os.path.basename(image_path)}')
    cv2.imwrite(output_path, img)
    metadata['output_path'] = output_path
    
    print(f'Processed: {image_path} -> {output_path} (Hands: {metadata["hands_detected"]}, Faces: {metadata["faces_detected"]})')
    return metadata

def batch_process(gesture_name=None):
    """
    Process all images in INPUT_DIR.
    
    Args:
        gesture_name: optional label to apply to all images in batch
    """
    ensure_dirs()
    
    if not os.path.exists(INPUT_DIR):
        print(f'Error: {INPUT_DIR} does not exist')
        return
    
    image_files = [f for f in os.listdir(INPUT_DIR) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    if not image_files:
        print(f'No images found in {INPUT_DIR}')
        return
    
    dataset = load_dataset()
    
    for img_file in image_files:
        img_path = os.path.join(INPUT_DIR, img_file)
        metadata = process_image(img_path, gesture_name)
        if metadata:
            dataset['images'].append(metadata)
    
    save_dataset(dataset)
    print(f'Processed {len(image_files)} images')

def interactive_labeling():
    """
    Interactive mode: ask user for gesture label and process all images.
    """
    # Check if stdin is available (when running as subprocess or in pipe)
    if not sys.stdin.isatty():
        print('✗ Error: stdin not available (not a TTY)')
        print('⚠ This tool must be run directly in a terminal with interactive input.')
        print('  Run: python hand_mapper.py')
        return
    
    ensure_dirs()
    
    print('\n=== Hand Sign Image Mapper ===')
    print(f'Input folder: {INPUT_DIR}')
    print(f'Output folder: {OUTPUT_DIR}')
    print(f'Dataset file: {DATASET_FILE}')
    
    try:
        gesture_name = input('\nEnter gesture label (e.g., thumbs_up, peace, fist, open_hand): ').strip()
    except (EOFError, KeyboardInterrupt):
        print('\n⚠ Input not available (EOF/Interrupt) - exiting')
        return
    
    if not gesture_name:
        gesture_name = 'unlabeled'
    
    batch_process(gesture_name)
    
    print(f'\nDataset loaded/updated: {DATASET_FILE}')
    with open(DATASET_FILE, 'r') as f:
        data = json.load(f)
        print(f'Total images in dataset: {len(data["images"])}')

if __name__ == '__main__':
    interactive_labeling()
