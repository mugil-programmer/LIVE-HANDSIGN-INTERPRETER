"""
Automatic Hand Image Mapper
Extracts hand landmarks from images in hand_sign_samples/
Uses filename (without extension) as the gesture label
"""

import os
import cv2
import json
import numpy as np
import mediapipe as mp
from pathlib import Path

# MediaPipe setup
try:
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5
    )
    print("✓ Using MediaPipe Solutions API")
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
        print(f"✓ Using Tasks HandLandmarker from {model_path}")
    else:
        raise Exception("hand_landmarker.task model not found")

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
    print(f'✓ Saved dataset to {DATASET_FILE}')

def extract_landmarks_from_image(image_path):
    """
    Extract hand landmarks from a single image.
    
    Returns:
        List of hand landmark dictionaries, or None if no hands found
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"✗ Failed to read image: {image_path}")
        return None
    
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, _ = image.shape
    
    # Detect hands
    try:
        # Solutions API
        results = hands.process(rgb_image)
        if results.multi_hand_landmarks:
            hand_data_list = []
            for hand_landmarks in results.multi_hand_landmarks:
                hand_dict = {
                    'landmarks': [
                        {'x': lm.x, 'y': lm.y, 'z': lm.z}
                        for lm in hand_landmarks.landmark
                    ]
                }
                hand_data_list.append(hand_dict)
            return hand_data_list
    except Exception as e:
        # Try Tasks API if Solutions fails
        try:
            from mediapipe.tasks.python.vision.core import image as mp_image
            mp_img = mp_image.Image.create_from_file(image_path)
            detection = hands.detect(mp_img)
            if detection.hand_landmarks:
                hand_data_list = []
                for hand_lm in detection.hand_landmarks:
                    hand_dict = {
                        'landmarks': [
                            {'x': lm.x, 'y': lm.y, 'z': lm.z}
                            for lm in hand_lm
                        ]
                    }
                    hand_data_list.append(hand_dict)
                return hand_data_list
        except Exception as e2:
            print(f"  ✗ Detection failed: {e2}")
            return None
    
    return None

def process_all_images():
    """
    Process all images in INPUT_DIR, extract landmarks, use filename as label.
    """
    ensure_dirs()
    
    # Get list of image files
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    image_files = []
    
    if not os.path.exists(INPUT_DIR):
        print(f"⚠ Input directory not found: {INPUT_DIR}")
        return
    
    for fname in os.listdir(INPUT_DIR):
        if fname.lower().endswith(image_extensions):
            image_files.append(fname)
    
    if not image_files:
        print(f"⚠ No image files found in {INPUT_DIR}")
        return
    
    print(f"\nFound {len(image_files)} image(s) to process...")
    
    # Load existing dataset
    dataset = load_dataset()
    
    processed_count = 0
    skipped_count = 0
    
    # Process each image
    for fname in sorted(image_files):
        # Get gesture label from filename (without extension)
        gesture_label = Path(fname).stem  # removes extension
        image_path = os.path.join(INPUT_DIR, fname)
        
        print(f"\nProcessing: {fname}")
        print(f"  Label: {gesture_label}")
        
        # Extract landmarks
        hand_data_list = extract_landmarks_from_image(image_path)
        
        if hand_data_list:
            # Add to dataset (one entry per hand found)
            for hand_idx, hand_data in enumerate(hand_data_list):
                entry = {
                    'image_name': fname,
                    'gesture_label': gesture_label,
                    'hand_index': hand_idx,
                    'landmarks': hand_data['landmarks']
                }
                dataset['images'].append(entry)
                print(f"  ✓ Hand {hand_idx+1}: {len(hand_data['landmarks'])} landmarks extracted")
            processed_count += 1
        else:
            print(f"  ⚠ No hands detected in image")
            skipped_count += 1
    
    # Save updated dataset
    if processed_count > 0:
        save_dataset(dataset)
        print(f"\n{'='*50}")
        print(f"Summary:")
        print(f"  Processed: {processed_count} image(s)")
        print(f"  Skipped: {skipped_count} image(s)")
        print(f"  Total entries in dataset: {len(dataset['images'])}")
        print(f"{'='*50}")
    else:
        print(f"\n✗ No images were successfully processed")

if __name__ == '__main__':
    print("\n=== Automatic Hand Image Mapper ===")
    print(f"Input folder: {INPUT_DIR}/")
    print(f"Output dataset: {DATASET_FILE}")
    print("\nExtracting landmarks from images...")
    print("Gesture label will be set from filename (without extension)")
    
    process_all_images()
