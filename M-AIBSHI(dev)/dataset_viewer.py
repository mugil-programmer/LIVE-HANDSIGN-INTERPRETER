"""
Hand Sign Dataset Viewer and Query Tool
View collected hand sign images and their landmark data.
"""

import json
import os
import sys
from pathlib import Path

DATASET_FILE = 'hand_sign_dataset.json'

def load_dataset():
    """Load the hand sign dataset."""
    if not os.path.exists(DATASET_FILE):
        print(f'Dataset file not found: {DATASET_FILE}')
        return None
    
    with open(DATASET_FILE, 'r') as f:
        return json.load(f)

def show_stats():
    """Display dataset statistics."""
    data = load_dataset()
    if not data:
        return
    
    images = data.get('images', [])
    print(f'\n=== Dataset Statistics ===')
    print(f'Total images: {len(images)}')
    
    # Count by gesture
    gesture_counts = {}
    for img in images:
        label = img.get('gesture_label', 'unlabeled')
        gesture_counts[label] = gesture_counts.get(label, 0) + 1
    
    print('\nGestures:')
    for gesture, count in sorted(gesture_counts.items()):
        print(f'  {gesture}: {count}')
    
    # Total hands and faces detected
    total_hands = sum(img.get('hands_detected', 0) for img in images)
    total_faces = sum(img.get('faces_detected', 0) for img in images)
    print(f'\nTotal hands detected: {total_hands}')
    print(f'Total faces detected: {total_faces}')
    
    # Position range statistics
    all_hand_positions = []
    for img in images:
        for hand in img.get('hands', []):
            pos = hand.get('position', {})
            if pos:
                all_hand_positions.append((pos.get('x'), pos.get('y')))
    
    if all_hand_positions:
        xs = [p[0] for p in all_hand_positions]
        ys = [p[1] for p in all_hand_positions]
        print(f'\nHand Position Stats:')
        print(f'  X range: {min(xs):.3f} to {max(xs):.3f}')
        print(f'  Y range: {min(ys):.3f} to {max(ys):.3f}')

def show_image_info(image_index):
    """Show detailed info for a specific image."""
    data = load_dataset()
    if not data:
        return
    
    images = data.get('images', [])
    if image_index < 0 or image_index >= len(images):
        print(f'Invalid image index: {image_index}')
        return
    
    img = images[image_index]
    print(f'\n=== Image {image_index} ===')
    print(f'Name: {img.get("image_name")}')
    print(f'Label: {img.get("gesture_label")}')
    print(f'Timestamp: {img.get("timestamp")}')
    print(f'Size: {img.get("image_size")}')
    print(f'Hands detected: {img.get("hands_detected")}')
    print(f'Faces detected: {img.get("faces_detected", 0)}')
    
    # Show face info
    faces = img.get('faces', [])
    if faces:
        print(f'\n  Faces ({len(faces)}):')
        for i, face in enumerate(faces):
            bbox = face.get('bbox', {})
            center = face.get('center', {})
            print(f'    Face {i}:')
            print(f'      Position: ({center.get("x")}, {center.get("y")})')
            print(f'      BBox: x={bbox.get("xmin")}, y={bbox.get("ymin")}, w={bbox.get("width")}, h={bbox.get("height")}')
            print(f'      Confidence: {face.get("confidence")}')
    
    # Show hand info with position
    hands = img.get('hands', [])
    if hands:
        print(f'\n  Hands ({len(hands)}):')
        for i, hand in enumerate(hands):
            position = hand.get('position', {})
            proximity = hand.get('hand_face_relation', {})
            landmarks = hand.get('landmarks', [])
            print(f'    Hand {i}:')
            print(f'      Position: ({position.get("x")}, {position.get("y")})')
            print(f'      Landmarks: {len(landmarks)} points')
            if proximity:
                print(f'      Face relation: {proximity.get("proximity_level")} (dist={proximity.get("distance")})')
            # Show first 3 landmarks as sample
            for j in range(min(3, len(landmarks))):
                lm = landmarks[j]
                print(f'        Point {j}: x={lm["x"]}, y={lm["y"]}, z={lm["z"]}')
            if len(landmarks) > 3:
                print(f'        ... and {len(landmarks) - 3} more points')

def list_images_by_gesture(gesture):
    """List all images for a specific gesture."""
    data = load_dataset()
    if not data:
        return
    
    images = data.get('images', [])
    matching = [img for img in images if img.get('gesture_label') == gesture]
    
    print(f'\n=== Images for gesture: {gesture} ===')
    if not matching:
        print('No images found')
        return
    
    for i, img in enumerate(matching):
        print(f'{i}: {img.get("image_name")} ({img.get("hands_detected")} hands)')

def export_landmarks(gesture=None):
    """Export landmarks and positions as a simple CSV for analysis."""
    data = load_dataset()
    if not data:
        return
    
    images = data.get('images', [])
    if gesture:
        images = [img for img in images if img.get('gesture_label') == gesture]
    
    output_file = f'landmarks_export_{gesture or "all"}.csv'
    
    with open(output_file, 'w') as f:
        f.write('image_name,gesture,hand_index,hand_x,hand_y,face_count,hand_face_proximity,landmark_index,lm_x,lm_y,lm_z\n')
        
        for img in images:
            img_name = img.get('image_name')
            label = img.get('gesture_label')
            faces = img.get('faces', [])
            face_count = len(faces)
            
            for hand in img.get('hands', []):
                hand_idx = hand.get('hand_index')
                hand_pos = hand.get('position', {})
                hand_x = hand_pos.get('x', '')
                hand_y = hand_pos.get('y', '')
                proximity = hand.get('hand_face_relation', {}).get('proximity_level', 'unknown')
                
                for lm_idx, lm in enumerate(hand.get('landmarks', [])):
                    f.write(f'{img_name},{label},{hand_idx},{hand_x},{hand_y},{face_count},{proximity},{lm_idx},{lm["x"]},{lm["y"]},{lm["z"]}\n')
    
    print(f'Exported {len(images)} images to {output_file}')

def interactive_viewer():
    """Interactive dataset viewer."""
    # Check if stdin is available (when running as subprocess or in pipe)
    if not sys.stdin.isatty():
        print('✗ Error: stdin not available (not a TTY)')
        print('⚠ This tool must be run directly in a terminal with interactive input.')
        print('  Run: python dataset_viewer.py')
        return
    
    data = load_dataset()
    if not data:
        return
    
    while True:
        print('\n=== Hand Sign Dataset Viewer ===')
        print('1. Show statistics')
        print('2. List images by gesture')
        print('3. Show image details')
        print('4. Export landmarks to CSV')
        print('5. Exit')
        
        try:
            choice = input('Enter choice (1-5): ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nExiting...')
            break
        
        if choice == '1':
            show_stats()
        elif choice == '2':
            gesture = input('Enter gesture name: ').strip()
            list_images_by_gesture(gesture)
        elif choice == '3':
            try:
                idx = int(input('Enter image index: ').strip())
                show_image_info(idx)
            except ValueError:
                print('Invalid index')
        elif choice == '4':
            gesture = input('Gesture (leave blank for all): ').strip() or None
            export_landmarks(gesture)
        elif choice == '5':
            break
        else:
            print('Invalid choice')

if __name__ == '__main__':
    interactive_viewer()
