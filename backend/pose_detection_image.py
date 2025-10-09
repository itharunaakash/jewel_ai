import mediapipe as mp
import cv2
import os
import sys
from PIL import Image
import numpy as np

# Initialize MediaPipe solutions
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

# Try to import rembg, if not available, provide fallback
try:
    from rembg import remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False
    print("Warning: rembg not available. Background removal will be disabled.")

def draw_all_landmarks_numbered(image, results):
    """
    Draw ALL MediaPipe landmarks with their index numbers - THIN VERSION
    """
    try:
        height, width = image.shape[:2]
        
        # Draw face landmarks with numbers (ALL 468 points) - VERY THIN
        if results.face_landmarks:
            face_landmarks = results.face_landmarks.landmark
            print(f"Drawing {len(face_landmarks)} face landmarks...")
            
            for i, landmark in enumerate(face_landmarks):
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                
                # Draw very small circle for each landmark
                cv2.circle(image, (x, y), 1, (0, 255, 0), -1)
                
                # Draw landmark number for ALL points - normal size
                cv2.putText(image, str(i), (x+2, y-2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
                
                # Highlight key jewelry points with slightly larger circles
                if i in [1, 10, 175, 234, 454]:  # Key jewelry points
                    cv2.circle(image, (x, y), 2, (255, 0, 0), 1)
                    cv2.putText(image, f"*{i}*", (x+2, y-8), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        
        # Draw pose landmarks with numbers - THIN
        if results.pose_landmarks:
            pose_landmarks = results.pose_landmarks.landmark
            print(f"Drawing {len(pose_landmarks)} pose landmarks...")
            
            for i, landmark in enumerate(pose_landmarks):
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                
                # Draw small circle for each landmark
                cv2.circle(image, (x, y), 1, (255, 255, 0), -1)
                
                # Draw landmark number - normal size
                cv2.putText(image, str(i), (x+3, y-3), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Draw left hand landmarks with numbers - THIN
        if results.left_hand_landmarks:
            left_hand = results.left_hand_landmarks.landmark
            print(f"Drawing {len(left_hand)} left hand landmarks...")
            
            for i, landmark in enumerate(left_hand):
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                
                # Draw small circle for each landmark
                cv2.circle(image, (x, y), 1, (255, 0, 255), -1)
                
                # Draw landmark number - normal size
                cv2.putText(image, f"L{i}", (x+3, y-3), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)
        
        # Draw right hand landmarks with numbers - THIN
        if results.right_hand_landmarks:
            right_hand = results.right_hand_landmarks.landmark
            print(f"Drawing {len(right_hand)} right hand landmarks...")
            
            for i, landmark in enumerate(right_hand):
                x = int(landmark.x * width)
                y = int(landmark.y * height)
                
                # Draw small circle for each landmark
                cv2.circle(image, (x, y), 1, (0, 255, 255), -1)
                
                # Draw landmark number - normal size
                cv2.putText(image, f"R{i}", (x+3, y-3), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
        
        # Add landmark count summary - thin
        total_landmarks = 0
        if results.face_landmarks:
            total_landmarks += len(results.face_landmarks.landmark)
        if results.pose_landmarks:
            total_landmarks += len(results.pose_landmarks.landmark)
        if results.left_hand_landmarks:
            total_landmarks += len(results.left_hand_landmarks.landmark)
        if results.right_hand_landmarks:
            total_landmarks += len(results.right_hand_landmarks.landmark)
        
        cv2.putText(image, f"TOTAL LANDMARKS: {total_landmarks}", (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return image
        
    except Exception as e:
        print(f"Error drawing numbered landmarks: {str(e)}")
        return image

def draw_connections_with_numbers(image, results):
    """
    Draw connection lines between landmarks with numbered endpoints - THIN VERSION
    """
    try:
        height, width = image.shape[:2]
        
        # Draw face connections with numbers - VERY THIN
        if results.face_landmarks:
            face_landmarks = results.face_landmarks.landmark
            # Get face connections from MediaPipe
            face_connections = mp_holistic.FACEMESH_TESSELATION
            
            for connection in face_connections:
                start_idx, end_idx = connection
                if start_idx < len(face_landmarks) and end_idx < len(face_landmarks):
                    start_point = face_landmarks[start_idx]
                    end_point = face_landmarks[end_idx]
                    
                    start_x = int(start_point.x * width)
                    start_y = int(start_point.y * height)
                    end_x = int(end_point.x * width)
                    end_y = int(end_point.y * height)
                    
                    # Draw very thin connection line
                    cv2.line(image, (start_x, start_y), (end_x, end_y), (0, 255, 0), 1)
                    
                    # Draw numbers at connection points (only for key points) - normal size
                    if start_idx in [1, 10, 175, 234, 454] or start_idx % 50 == 0:
                        cv2.putText(image, str(start_idx), (start_x+2, start_y-2), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
                    if end_idx in [1, 10, 175, 234, 454] or end_idx % 50 == 0:
                        cv2.putText(image, str(end_idx), (end_x+2, end_y-2), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)
        
        # Draw pose connections with numbers - THIN
        if results.pose_landmarks:
            pose_landmarks = results.pose_landmarks.landmark
            pose_connections = mp_holistic.POSE_CONNECTIONS
            
            for connection in pose_connections:
                start_idx, end_idx = connection
                if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                    start_point = pose_landmarks[start_idx]
                    end_point = pose_landmarks[end_idx]
                    
                    start_x = int(start_point.x * width)
                    start_y = int(start_point.y * height)
                    end_x = int(end_point.x * width)
                    end_y = int(end_point.y * height)
                    
                    # Draw thin connection line
                    cv2.line(image, (start_x, start_y), (end_x, end_y), (255, 255, 0), 1)
                    
                    # Draw numbers at connection points - normal size
                    cv2.putText(image, str(start_idx), (start_x+3, start_y-3), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                    cv2.putText(image, str(end_idx), (end_x+3, end_y-3), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Draw left hand connections with numbers - THIN
        if results.left_hand_landmarks:
            left_hand = results.left_hand_landmarks.landmark
            hand_connections = mp_holistic.HAND_CONNECTIONS
            
            for connection in hand_connections:
                start_idx, end_idx = connection
                if start_idx < len(left_hand) and end_idx < len(left_hand):
                    start_point = left_hand[start_idx]
                    end_point = left_hand[end_idx]
                    
                    start_x = int(start_point.x * width)
                    start_y = int(start_point.y * height)
                    end_x = int(end_point.x * width)
                    end_y = int(end_point.y * height)
                    
                    # Draw thin connection line
                    cv2.line(image, (start_x, start_y), (end_x, end_y), (255, 0, 255), 1)
                    
                    # Draw numbers at connection points - normal size
                    cv2.putText(image, f"L{start_idx}", (start_x+2, start_y-2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)
                    cv2.putText(image, f"L{end_idx}", (end_x+2, end_y-2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)
        
        # Draw right hand connections with numbers - THIN
        if results.right_hand_landmarks:
            right_hand = results.right_hand_landmarks.landmark
            hand_connections = mp_holistic.HAND_CONNECTIONS
            
            for connection in hand_connections:
                start_idx, end_idx = connection
                if start_idx < len(right_hand) and end_idx < len(right_hand):
                    start_point = right_hand[start_idx]
                    end_point = right_hand[end_idx]
                    
                    start_x = int(start_point.x * width)
                    start_y = int(start_point.y * height)
                    end_x = int(end_point.x * width)
                    end_y = int(end_point.y * height)
                    
                    # Draw thin connection line
                    cv2.line(image, (start_x, start_y), (end_x, end_y), (0, 255, 255), 1)
                    
                    # Draw numbers at connection points - normal size
                    cv2.putText(image, f"R{start_idx}", (start_x+2, start_y-2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
                    cv2.putText(image, f"R{end_idx}", (end_x+2, end_y-2), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 255), 1)
        
        return image
        
    except Exception as e:
        print(f"Error drawing connections with numbers: {str(e)}")
        return image

def draw_jewelry_placement_points(image, results):
    """
    Draw specific points for jewelry placement on the image with jewelry names
    """
    try:
        height, width = image.shape[:2]
        
        # Draw face jewelry points
        if results.face_landmarks:
            face_landmarks = results.face_landmarks.landmark
            
            # EARRINGS - Left ear - THIN
            left_ear_x = int(face_landmarks[234].x * width)
            left_ear_y = int(face_landmarks[234].y * height)
            cv2.circle(image, (left_ear_x, left_ear_y), 8, (0, 255, 0), 1)  # Thin outer ring
            cv2.circle(image, (left_ear_x, left_ear_y), 3, (0, 255, 0), -1)  # Small inner circle
            cv2.putText(image, "EARRING", (left_ear_x-30, left_ear_y-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(image, "L-234", (left_ear_x-20, left_ear_y-3), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            
            # EARRINGS - Right ear - THIN
            right_ear_x = int(face_landmarks[454].x * width)
            right_ear_y = int(face_landmarks[454].y * height)
            cv2.circle(image, (right_ear_x, right_ear_y), 8, (0, 255, 0), 1)  # Thin outer ring
            cv2.circle(image, (right_ear_x, right_ear_y), 3, (0, 255, 0), -1)  # Small inner circle
            cv2.putText(image, "EARRING", (right_ear_x-30, right_ear_y-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(image, "R-454", (right_ear_x-20, right_ear_y-3), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            
            # NOSE RING - Nose tip - THIN
            nose_x = int(face_landmarks[1].x * width)
            nose_y = int(face_landmarks[1].y * height)
            cv2.circle(image, (nose_x, nose_y), 5, (255, 0, 0), 1)
            cv2.circle(image, (nose_x, nose_y), 2, (255, 0, 0), -1)
            cv2.putText(image, "NOSE RING", (nose_x-35, nose_y-12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            cv2.putText(image, "1", (nose_x-3, nose_y+12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            
            # BINDI - Forehead center - THIN
            forehead_x = int(face_landmarks[10].x * width)
            forehead_y = int(face_landmarks[10].y * height)
            cv2.circle(image, (forehead_x, forehead_y), 5, (0, 0, 255), 1)
            cv2.circle(image, (forehead_x, forehead_y), 2, (0, 0, 255), -1)
            cv2.putText(image, "BINDI", (forehead_x-20, forehead_y-12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.putText(image, "10", (forehead_x-6, forehead_y+12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Draw pose jewelry points
        if results.pose_landmarks:
            pose_landmarks = results.pose_landmarks.landmark
            
            # BRACELET - Left wrist - THIN
            left_wrist_x = int(pose_landmarks[15].x * width)
            left_wrist_y = int(pose_landmarks[15].y * height)
            cv2.circle(image, (left_wrist_x, left_wrist_y), 6, (255, 255, 0), 1)
            cv2.circle(image, (left_wrist_x, left_wrist_y), 3, (255, 255, 0), -1)
            cv2.putText(image, "BRACELET", (left_wrist_x-35, left_wrist_y-12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(image, "L-15", (left_wrist_x-15, left_wrist_y+15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            
            # BRACELET - Right wrist - THIN
            right_wrist_x = int(pose_landmarks[16].x * width)
            right_wrist_y = int(pose_landmarks[16].y * height)
            cv2.circle(image, (right_wrist_x, right_wrist_y), 6, (255, 255, 0), 1)
            cv2.circle(image, (right_wrist_x, right_wrist_y), 3, (255, 255, 0), -1)
            cv2.putText(image, "BRACELET", (right_wrist_x-35, right_wrist_y-12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            cv2.putText(image, "R-16", (right_wrist_x-15, right_wrist_y+15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            
            # WATCH - Left wrist (traditional watch placement) - THIN
            watch_x = left_wrist_x
            watch_y = left_wrist_y
            cv2.rectangle(image, (watch_x-12, watch_y-6), (watch_x+12, watch_y+6), (255, 165, 0), 1)
            cv2.putText(image, "WATCH", (watch_x-20, watch_y-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)
            
            # NECKLACE - Neck area (between shoulders) - THIN
            neck_x = int((pose_landmarks[11].x + pose_landmarks[12].x) / 2 * width)
            neck_y = int((pose_landmarks[11].y + pose_landmarks[12].y) / 2 * height)
            cv2.circle(image, (neck_x, neck_y), 8, (0, 255, 255), 1)
            cv2.circle(image, (neck_x, neck_y), 3, (0, 255, 255), -1)
            cv2.putText(image, "NECKLACE", (neck_x-35, neck_y-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(image, "11-12", (neck_x-15, neck_y+15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        
        # Draw hand jewelry points - THIN
        if results.left_hand_landmarks:
            left_hand = results.left_hand_landmarks.landmark
            # RING - Left hand ring finger - THIN
            ring_x = int(left_hand[16].x * width)
            ring_y = int(left_hand[16].y * height)
            cv2.circle(image, (ring_x, ring_y), 5, (255, 0, 255), 1)
            cv2.circle(image, (ring_x, ring_y), 2, (255, 0, 255), -1)
            cv2.putText(image, "RING", (ring_x-15, ring_y-12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            cv2.putText(image, "L-16", (ring_x-12, ring_y+12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)
        
        if results.right_hand_landmarks:
            right_hand = results.right_hand_landmarks.landmark
            # RING - Right hand ring finger - THIN
            ring_x = int(right_hand[16].x * width)
            ring_y = int(right_hand[16].y * height)
            cv2.circle(image, (ring_x, ring_y), 5, (255, 0, 255), 1)
            cv2.circle(image, (ring_x, ring_y), 2, (255, 0, 255), -1)
            cv2.putText(image, "RING", (ring_x-15, ring_y-12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            cv2.putText(image, "R-16", (ring_x-12, ring_y+12), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 255), 1)
        
        # Add jewelry legend - normal size
        legend_y = 30
        cv2.putText(image, "JEWELRY PLACEMENT POINTS:", (10, legend_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        legend_y += 25
        
        jewelry_types = [
            ("EARRING", (0, 255, 0)),
            ("NOSE RING", (255, 0, 0)),
            ("BINDI", (0, 0, 255)),
            ("BRACELET", (255, 255, 0)),
            ("WATCH", (255, 165, 0)),
            ("NECKLACE", (0, 255, 255)),
            ("RING", (255, 0, 255))
        ]
        
        for jewelry_name, color in jewelry_types:
            cv2.circle(image, (20, legend_y), 6, color, -1)
            cv2.putText(image, jewelry_name, (35, legend_y+5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            legend_y += 20
        
        return image
        
    except Exception as e:
        print(f"Error drawing jewelry placement points: {str(e)}")
        return image

def process_image(image_path):
    """
    Process a single image for pose detection using MediaPipe holistic model
    Returns the annotated image with pose landmarks
    """
    try:
        # Check if image file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Read the image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from: {image_path}")
        
        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Initialize holistic model
        with mp_holistic.Holistic(static_image_mode=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            # Process the image
            results = holistic.process(rgb_image)
            
            # Convert back to BGR for rendering
            annotated_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
            
            # Draw face landmarks with custom styling
            if results.face_landmarks:
                mp_drawing.draw_landmarks(annotated_image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION, 
                                         mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
                                         mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1))
            
            # Draw right hand landmarks
            if results.right_hand_landmarks:
                mp_drawing.draw_landmarks(annotated_image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                                         mp_drawing.DrawingSpec(color=(80,22,10), thickness=2, circle_radius=4),
                                         mp_drawing.DrawingSpec(color=(80,44,121), thickness=2, circle_radius=2))
            
            # Draw left hand landmarks
            if results.left_hand_landmarks:
                mp_drawing.draw_landmarks(annotated_image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
                                         mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4),
                                         mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2))
            
            # Draw pose landmarks
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(annotated_image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, 
                                         mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
                                         mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))
            
            # Draw all numbered landmarks
            annotated_image = draw_all_landmarks_numbered(annotated_image, results)
            
            # Draw connections with numbers
            annotated_image = draw_connections_with_numbers(annotated_image, results)
            
            # Draw jewelry placement points (larger circles for key points)
            annotated_image = draw_jewelry_placement_points(annotated_image, results)
        
        return annotated_image, results
        
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return None, None

def save_annotated_image(annotated_image, output_path):
    """
    Save the annotated image to specified output path
    """
    try:
        cv2.imwrite(output_path, annotated_image)
        print(f"Annotated image saved to: {output_path}")
        return True
    except Exception as e:
        print(f"Error saving image: {str(e)}")
        return False

def save_all_landmarks_to_file(results, output_file="all_landmarks.txt"):
    """
    Save all landmark coordinates to a text file
    """
    try:
        with open(output_file, 'w') as f:
            f.write("=== ALL MEDIAPIPE LANDMARKS ===\n\n")
            
            # Face landmarks (ALL 468 points)
            if results.face_landmarks:
                f.write(f"--- FACE LANDMARKS ({len(results.face_landmarks.landmark)} points) ---\n")
                for i, landmark in enumerate(results.face_landmarks.landmark):
                    f.write(f"Face {i:3d}: x={landmark.x:.6f}, y={landmark.y:.6f}, z={landmark.z:.6f}\n")
                f.write("\n")
            
            # Pose landmarks (33 points)
            if results.pose_landmarks:
                f.write(f"--- POSE LANDMARKS ({len(results.pose_landmarks.landmark)} points) ---\n")
                for i, landmark in enumerate(results.pose_landmarks.landmark):
                    f.write(f"Pose {i:2d}: x={landmark.x:.6f}, y={landmark.y:.6f}, z={landmark.z:.6f}\n")
                f.write("\n")
            
            # Left hand landmarks (21 points)
            if results.left_hand_landmarks:
                f.write(f"--- LEFT HAND LANDMARKS ({len(results.left_hand_landmarks.landmark)} points) ---\n")
                for i, landmark in enumerate(results.left_hand_landmarks.landmark):
                    f.write(f"LHand {i:2d}: x={landmark.x:.6f}, y={landmark.y:.6f}, z={landmark.z:.6f}\n")
                f.write("\n")
            
            # Right hand landmarks (21 points)
            if results.right_hand_landmarks:
                f.write(f"--- RIGHT HAND LANDMARKS ({len(results.right_hand_landmarks.landmark)} points) ---\n")
                for i, landmark in enumerate(results.right_hand_landmarks.landmark):
                    f.write(f"RHand {i:2d}: x={landmark.x:.6f}, y={landmark.y:.6f}, z={landmark.z:.6f}\n")
                f.write("\n")
            
            # Summary
            total_landmarks = 0
            if results.face_landmarks:
                total_landmarks += len(results.face_landmarks.landmark)
            if results.pose_landmarks:
                total_landmarks += len(results.pose_landmarks.landmark)
            if results.left_hand_landmarks:
                total_landmarks += len(results.left_hand_landmarks.landmark)
            if results.right_hand_landmarks:
                total_landmarks += len(results.right_hand_landmarks.landmark)
            
            f.write(f"TOTAL LANDMARKS: {total_landmarks}\n")
            f.write("=" * 50)
        
        print(f"All landmarks saved to: {output_file}")
        
    except Exception as e:
        print(f"Error saving landmarks to file: {str(e)}")

def print_landmark_info(results):
    """
    Print detailed landmark information to console
    """
    try:
        print("\n=== MEDIAPIPE LANDMARK INFORMATION ===")
        
        if results.face_landmarks:
            print(f"\n--- FACE LANDMARKS ---")
            print(f"Total face landmarks: {len(results.face_landmarks.landmark)}")
            print("Key face landmarks for jewelry:")
            print("  - Landmark 1: Nose tip (nose ring)")
            print("  - Landmark 10: Forehead center (bindi)")
            print("  - Landmark 175: Chin center")
            print("  - Landmark 234: Left ear (earring)")
            print("  - Landmark 454: Right ear (earring)")
            print(f"  - ALL {len(results.face_landmarks.landmark)} face points are now displayed!")
        
        if results.pose_landmarks:
            print(f"\n--- POSE LANDMARKS ---")
            print(f"Total pose landmarks: {len(results.pose_landmarks.landmark)}")
            print("Key pose landmarks for jewelry:")
            print("  - Landmark 11: Left shoulder")
            print("  - Landmark 12: Right shoulder")
            print("  - Landmark 15: Left wrist (bracelet/watch)")
            print("  - Landmark 16: Right wrist (bracelet/watch)")
        
        if results.left_hand_landmarks:
            print(f"\n--- LEFT HAND LANDMARKS ---")
            print(f"Total left hand landmarks: {len(results.left_hand_landmarks.landmark)}")
            print("Key left hand landmarks for jewelry:")
            print("  - Landmark 8: Index finger tip")
            print("  - Landmark 12: Middle finger tip")
            print("  - Landmark 16: Ring finger tip")
        
        if results.right_hand_landmarks:
            print(f"\n--- RIGHT HAND LANDMARKS ---")
            print(f"Total right hand landmarks: {len(results.right_hand_landmarks.landmark)}")
            print("Key right hand landmarks for jewelry:")
            print("  - Landmark 8: Index finger tip")
            print("  - Landmark 12: Middle finger tip")
            print("  - Landmark 16: Ring finger tip")
        
        print("=" * 50)
        
    except Exception as e:
        print(f"Error printing landmark info: {str(e)}")

def process_jewelry_image(input_path, output_path=None):
    """
    Remove background from jewelry image and save as transparent PNG.
    
    Args:
        input_path: Path to input jewelry image
        output_path: Optional output path, defaults to input_name_transparent.png
    
    Returns:
        str: Path to the processed transparent image
    """
    if not REMBG_AVAILABLE:
        raise Exception("rembg not available. Please install with: pip install rembg")
    
    # Validate input file exists
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")
    
    # Generate output path if not provided
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{base_name}_transparent.png")
    
    try:
        # Load the jewelry image
        print(f"Processing jewelry image: {input_path}")
        input_image = Image.open(input_path)
        
        # Remove background using rembg
        output_image = remove(input_image)
        
        # Save as PNG with transparency
        output_image.save(output_path, "PNG")
        print(f"Background removed and saved: {output_path}")
        
        return output_path
        
    except Exception as e:
        raise Exception(f"Failed to process jewelry image: {e}")

def overlay_jewelry_on_landmarks(image, jewelry_path, landmark_x, landmark_y, scale_factor=1.0):
    """
    Overlay transparent jewelry image on detected landmark position
    
    Args:
        image: OpenCV image (BGR format)
        jewelry_path: Path to transparent jewelry PNG
        landmark_x, landmark_y: Position to place jewelry
        scale_factor: Scale factor for jewelry size (default 1.0)
    
    Returns:
        OpenCV image with jewelry overlaid
    """
    try:
        # Load transparent jewelry image
        jewelry_pil = Image.open(jewelry_path)
        
        # Resize jewelry if scale factor is not 1.0
        if scale_factor != 1.0:
            new_size = (int(jewelry_pil.width * scale_factor), int(jewelry_pil.height * scale_factor))
            jewelry_pil = jewelry_pil.resize(new_size, Image.Resampling.LANCZOS)
        
        # Convert PIL to OpenCV format (RGBA)
        jewelry_cv = cv2.cvtColor(np.array(jewelry_pil), cv2.COLOR_RGBA2BGRA)
        
        # Get jewelry dimensions
        jewelry_h, jewelry_w = jewelry_cv.shape[:2]
        
        # Calculate position to center jewelry on landmark
        start_x = landmark_x - jewelry_w // 2
        start_y = landmark_y - jewelry_h // 2
        
        # Ensure jewelry fits within image bounds
        start_x = max(0, min(start_x, image.shape[1] - jewelry_w))
        start_y = max(0, min(start_y, image.shape[0] - jewelry_h))
        
        # Convert main image to BGRA for alpha blending
        if image.shape[2] == 3:
            image_bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        else:
            image_bgra = image.copy()
        
        # Create ROI for jewelry placement
        roi = image_bgra[start_y:start_y+jewelry_h, start_x:start_x+jewelry_w]
        
        # Alpha blend jewelry onto image
        alpha = jewelry_cv[:, :, 3] / 255.0
        for c in range(3):  # BGR channels
            roi[:, :, c] = (1 - alpha) * roi[:, :, c] + alpha * jewelry_cv[:, :, c]
        
        # Convert back to BGR
        result_image = cv2.cvtColor(image_bgra, cv2.COLOR_BGRA2BGR)
        
        return result_image
        
    except Exception as e:
        print(f"Error overlaying jewelry: {str(e)}")
        return image

def detect_earrings_comprehensive(results, image_shape):
    """
    Comprehensive earring detection using multiple ear landmarks
    """
    try:
        height, width = image_shape[:2]
        earring_info = {}
        
        if results.face_landmarks:
            face_landmarks = results.face_landmarks.landmark
            
            # Left ear comprehensive detection
            left_ear_landmarks = [233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429, 430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445, 446, 447, 448, 449, 450, 451, 452, 453, 454]
            
            # Filter valid left ear landmarks
            valid_left_ear = [idx for idx in left_ear_landmarks if idx < len(face_landmarks)]
            
            if valid_left_ear:
                # Calculate left ear center
                left_ear_x = sum(face_landmarks[idx].x for idx in valid_left_ear) / len(valid_left_ear) * width
                left_ear_y = sum(face_landmarks[idx].y for idx in valid_left_ear) / len(valid_left_ear) * height
                
                earring_info['left_ear'] = {
                    'center_x': int(left_ear_x),
                    'center_y': int(left_ear_y),
                    'landmarks_used': len(valid_left_ear),
                    'detection_radius': 30
                }
            
            # Right ear comprehensive detection
            right_ear_landmarks = [454, 455, 456, 457, 458, 459, 460, 461, 462, 463, 464, 465, 466, 467]
            
            # Filter valid right ear landmarks
            valid_right_ear = [idx for idx in right_ear_landmarks if idx < len(face_landmarks)]
            
            if valid_right_ear:
                # Calculate right ear center
                right_ear_x = sum(face_landmarks[idx].x for idx in valid_right_ear) / len(valid_right_ear) * width
                right_ear_y = sum(face_landmarks[idx].y for idx in valid_right_ear) / len(valid_right_ear) * height
                
                earring_info['right_ear'] = {
                    'center_x': int(right_ear_x),
                    'center_y': int(right_ear_y),
                    'landmarks_used': len(valid_right_ear),
                    'detection_radius': 30
                }
        
        return earring_info
        
    except Exception as e:
        print(f"Error in comprehensive earring detection: {str(e)}")
        return {}

def print_connection_info():
    """
    Print connection information for all body parts
    """
    try:
        print("\n=== CONNECTION INFORMATION ===")
        
        print("\n--- FACE CONNECTIONS ---")
        print("Face uses FACEMESH_TESSELATION with 468 landmarks")
        print("Key connections for jewelry placement:")
        print("  - Ear connections: 234-454 (left to right ear)")
        print("  - Nose connections: 1-2, 1-4 (nose tip to sides)")
        print("  - Forehead connections: 10-151 (forehead to temple)")
        
        print("\n--- POSE CONNECTIONS ---")
        print("Pose uses POSE_CONNECTIONS with 33 landmarks")
        print("Key connections for jewelry placement:")
        print("  - Shoulder line: 11-12 (left to right shoulder)")
        print("  - Arm connections: 11-13-15 (left arm), 12-14-16 (right arm)")
        print("  - Wrist connections: 15-17-19-21 (left hand), 16-18-20-22 (right hand)")
        
        print("\n--- HAND CONNECTIONS ---")
        print("Hands use HAND_CONNECTIONS with 21 landmarks each")
        print("Key connections for jewelry placement:")
        print("  - Finger connections: 0-1-2-3-4 (thumb), 0-5-6-7-8 (index)")
        print("  - Ring finger: 0-13-14-15-16 (left), 0-13-14-15-16 (right)")
        print("  - Wrist connections: 0-5, 0-9, 0-13, 0-17 (base connections)")
        
        print("=" * 50)
        
    except Exception as e:
        print(f"Error printing connection info: {str(e)}")

def display_image(image, window_name="Pose Detection", max_width=800, max_height=600):
    """
    Display the image in a resized window for better usability
    """
    try:
        # Get original image dimensions
        height, width = image.shape[:2]
        
        # Calculate scaling factor to fit within max dimensions
        scale_w = max_width / width
        scale_h = max_height / height
        scale = min(scale_w, scale_h, 1.0)  # Don't scale up, only down
        
        # Calculate new dimensions
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize image if needed
        if scale < 1.0:
            resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        else:
            resized_image = image
        
        # Create window with proper size
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, new_width, new_height)
        cv2.imshow(window_name, resized_image)
        
        
        print(f"Displaying image (resized to {new_width}x{new_height})")
        print("Press any key to close the window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"Error displaying image: {str(e)}")

def main():
    """
    Main function to process images for pose detection
    """
    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python pose_detection_image.py <image_path> [output_path] [max_width] [max_height] [jewelry_path]")
        print("Example: python pose_detection_image.py input.jpg output_annotated.jpg 800 600 jewelry.png")
        print("Default window size: 800x600")
        print("Jewelry overlay: Optional transparent PNG to overlay on landmarks")
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "annotated_" + os.path.basename(input_path)
    
    # Parse window size arguments
    max_width = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    max_height = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    
    # Parse jewelry path
    jewelry_path = sys.argv[5] if len(sys.argv) > 5 else None
    
    print(f"Processing image: {input_path}")
    print(f"Window size: {max_width}x{max_height}")
    if jewelry_path:
        print(f"Jewelry overlay: {jewelry_path}")
    
    # Process the image
    annotated_image, results = process_image(input_path)
    
    if annotated_image is not None:
        # Apply jewelry overlay if provided
        if jewelry_path and os.path.exists(jewelry_path):
            try:
                # Get earring positions
                earring_info = detect_earrings_comprehensive(results, annotated_image.shape)
                
                if 'left_ear' in earring_info:
                    left = earring_info['left_ear']
                    annotated_image = overlay_jewelry_on_landmarks(
                        annotated_image, jewelry_path, 
                        left['center_x'], left['center_y'], 0.5
                    )
                    print(f"Applied jewelry to left ear at ({left['center_x']}, {left['center_y']})")
                
                if 'right_ear' in earring_info:
                    right = earring_info['right_ear']
                    annotated_image = overlay_jewelry_on_landmarks(
                        annotated_image, jewelry_path, 
                        right['center_x'], right['center_y'], 0.5
                    )
                    print(f"Applied jewelry to right ear at ({right['center_x']}, {right['center_y']})")
                    
            except Exception as e:
                print(f"Error applying jewelry overlay: {e}")
        
        # Save the annotated image
        if save_annotated_image(annotated_image, output_path):
            print("Image processing completed successfully!")
            
            # Print landmark information
            print_landmark_info(results)
            
            # Save all landmarks to file
            save_all_landmarks_to_file(results, "all_landmarks.txt")
            
            # Print connection information
            print_connection_info()
            
            # Comprehensive earring detection
            earring_info = detect_earrings_comprehensive(results, annotated_image.shape)
            if earring_info:
                print("\n=== COMPREHENSIVE EARRING DETECTION ===")
                if 'left_ear' in earring_info:
                    left = earring_info['left_ear']
                    print(f"Left Ear: Center({left['center_x']}, {left['center_y']}), "
                          f"Landmarks: {left['landmarks_used']}, Radius: {left['detection_radius']}")
                if 'right_ear' in earring_info:
                    right = earring_info['right_ear']
                    print(f"Right Ear: Center({right['center_x']}, {right['center_y']}), "
                          f"Landmarks: {right['landmarks_used']}, Radius: {right['detection_radius']}")
                print("=" * 50)
            
            # Display the result with custom window size
            display_image(annotated_image, max_width=max_width, max_height=max_height)
        else:
            print("Failed to save annotated image")
    else:
        print("Failed to process image")

if __name__ == "__main__":
    main()
