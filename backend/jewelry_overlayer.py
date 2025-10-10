import cv2
import numpy as np
from PIL import Image
import os
import json
from typing import Dict, List, Tuple, Optional
from dynamic_scaling_system import DynamicScalingSystem
import mediapipe as mp

# Try to import rembg, if not available, provide fallback
try:
    from rembg import remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False
    print("Warning: rembg not available. Background removal will be disabled.")

class JewelryOverlayer:
    """
    Comprehensive jewelry placement system using MediaPipe landmarks
    """
    
    def __init__(self):
        self.jewelry_types = {
            'earring': {
                'landmarks': ['face'],
                'primary_points': [234, 454],  # Left and right ear - EXACT marker positions
                'backup_points': [233, 453],   # Alternative ear points
                'scale_factor': 0.3,
                'placement_offset': (0, 0)     # No offset - use exact landmark position
            },
            'nose_ring': {
                'landmarks': ['face'],
                'primary_points': [1],          # Nose tip - EXACT marker position
                'backup_points': [2, 4],        # Nose sides
                'scale_factor': 0.2,
                'placement_offset': (0, 0)      # No offset - use exact landmark position
            },
            'bindi': {
                'landmarks': ['face'],
                'primary_points': [10],         # Forehead center - EXACT marker position
                'backup_points': [151],         # Temple area
                'scale_factor': 0.15,
                'placement_offset': (0, 0)      # No offset - use exact landmark position
            },
            'necklace': {
                'landmarks': ['pose'],
                'primary_points': [11, 12],     # Shoulders - EXACT marker position (midpoint)
                'backup_points': [],
                'scale_factor': 0.3,            # Reduced from 0.8 to 0.3 for smaller necklace
                'placement_offset': (0, 0)      # No offset - use exact midpoint position
            },
            'bracelet': {
                'landmarks': ['pose'],
                'primary_points': [15, 16],     # Wrists - EXACT marker positions
                'backup_points': [],
                'scale_factor': 0.4,
                'placement_offset': (0, 0)      # No offset - use exact landmark position
            },
            'ring': {
                'landmarks': ['left_hand', 'right_hand'],
                'primary_points': [16],         # Ring finger tip - EXACT marker positions
                'backup_points': [8, 12],       # Index and middle finger
                'scale_factor': 0.15,
                'placement_offset': (0, 0)      # No offset - use exact landmark position
            },
            'watch': {
                'landmarks': ['pose'],
                'primary_points': [15],         # Left wrist - EXACT marker position
                'backup_points': [16],          # Right wrist
                'scale_factor': 0.6,
                'placement_offset': (0, 0)      # No offset - use exact landmark position
            }
        }
    
    def extract_all_landmarks(self, results) -> Dict:
        """
        Extract all available landmarks from MediaPipe results
        """
        landmarks = {}
        
        try:
            # Face landmarks (468 points)
            if results.face_landmarks:
                face_landmarks = results.face_landmarks.landmark
                landmarks['face'] = []
                for i, landmark in enumerate(face_landmarks):
                    landmarks['face'].append({
                        'index': i,
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z,
                        'visibility': getattr(landmark, 'visibility', 1.0)
                    })
            
            # Pose landmarks (33 points)
            if results.pose_landmarks:
                pose_landmarks = results.pose_landmarks.landmark
                landmarks['pose'] = []
                for i, landmark in enumerate(pose_landmarks):
                    landmarks['pose'].append({
                        'index': i,
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z,
                        'visibility': getattr(landmark, 'visibility', 1.0)
                    })
            
            # Left hand landmarks (21 points)
            if results.left_hand_landmarks:
                left_hand = results.left_hand_landmarks.landmark
                landmarks['left_hand'] = []
                for i, landmark in enumerate(left_hand):
                    landmarks['left_hand'].append({
                        'index': i,
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z,
                        'visibility': getattr(landmark, 'visibility', 1.0)
                    })
            
            # Right hand landmarks (21 points)
            if results.right_hand_landmarks:
                right_hand = results.right_hand_landmarks.landmark
                landmarks['right_hand'] = []
                for i, landmark in enumerate(right_hand):
                    landmarks['right_hand'].append({
                        'index': i,
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z,
                        'visibility': getattr(landmark, 'visibility', 1.0)
                    })
            
            return landmarks
            
        except Exception as e:
            print(f"Error extracting landmarks: {str(e)}")
            return {}
    
    def remove_background(self, jewelry_path: str, output_path: str = None) -> str:
        """
        Remove background from jewelry image using rembg
        """
        if not REMBG_AVAILABLE:
            raise Exception("rembg not available. Please install with: pip install rembg")
        
        if not os.path.exists(jewelry_path):
            raise FileNotFoundError(f"Jewelry image not found: {jewelry_path}")
        
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(jewelry_path))[0]
            output_dir = "outputs"
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"{base_name}_transparent.png")
        
        try:
            print(f"Removing background from: {jewelry_path}")
            input_image = Image.open(jewelry_path)
            output_image = remove(input_image)
            output_image.save(output_path, "PNG")
            print(f"Background removed and saved: {output_path}")
            return output_path
        except Exception as e:
            raise Exception(f"Failed to remove background: {e}")
    
    def get_placement_position(self, landmarks: Dict, jewelry_type: str, image_shape: Tuple) -> List[Dict]:
        """
        Calculate placement positions for jewelry based on type and landmarks
        Uses EXACT same positioning as the visual markers in pose_detection_image.py
        """
        height, width = image_shape[:2]
        positions = []
        
        if jewelry_type not in self.jewelry_types:
            print(f"Unknown jewelry type: {jewelry_type}")
            return positions
        
        config = self.jewelry_types[jewelry_type]
        
        try:
            for landmark_group in config['landmarks']:
                if landmark_group not in landmarks:
                    continue
                
                group_landmarks = landmarks[landmark_group]
                
                # Use EXACT same positioning logic as pose_detection_image.py
                if jewelry_type == 'earring':
                    # EARRINGS - Left ear (landmark 234)
                    if len(group_landmarks) > 234:
                        left_ear_landmark = group_landmarks[234]
                        if left_ear_landmark['visibility'] > 0.5:
                            x = int(left_ear_landmark['x'] * width)
                            y = int(left_ear_landmark['y'] * height)
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': landmark_group,
                                'landmark_index': 234,
                                'confidence': left_ear_landmark['visibility'],
                                'jewelry_type': jewelry_type,
                                'side': 'left'
                            })
                    
                    # EARRINGS - Right ear (landmark 454)
                    if len(group_landmarks) > 454:
                        right_ear_landmark = group_landmarks[454]
                        if right_ear_landmark['visibility'] > 0.5:
                            x = int(right_ear_landmark['x'] * width)
                            y = int(right_ear_landmark['y'] * height)
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': landmark_group,
                                'landmark_index': 454,
                                'confidence': right_ear_landmark['visibility'],
                                'jewelry_type': jewelry_type,
                                'side': 'right'
                            })
                
                elif jewelry_type == 'nose_ring':
                    # NOSE RING - Nose tip (landmark 1)
                    if len(group_landmarks) > 1:
                        nose_landmark = group_landmarks[1]
                        if nose_landmark['visibility'] > 0.5:
                            x = int(nose_landmark['x'] * width)
                            y = int(nose_landmark['y'] * height)
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': landmark_group,
                                'landmark_index': 1,
                                'confidence': nose_landmark['visibility'],
                                'jewelry_type': jewelry_type
                            })
                
                elif jewelry_type == 'bindi':
                    # BINDI - Forehead center (landmark 10)
                    if len(group_landmarks) > 10:
                        forehead_landmark = group_landmarks[10]
                        if forehead_landmark['visibility'] > 0.5:
                            x = int(forehead_landmark['x'] * width)
                            y = int(forehead_landmark['y'] * height)
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': landmark_group,
                                'landmark_index': 10,
                                'confidence': forehead_landmark['visibility'],
                                'jewelry_type': jewelry_type
                            })
                
                elif jewelry_type == 'bracelet':
                    # BRACELET - Left wrist (landmark 15)
                    if len(group_landmarks) > 15:
                        left_wrist_landmark = group_landmarks[15]
                        if left_wrist_landmark['visibility'] > 0.5:
                            x = int(left_wrist_landmark['x'] * width)
                            y = int(left_wrist_landmark['y'] * height)
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': landmark_group,
                                'landmark_index': 15,
                                'confidence': left_wrist_landmark['visibility'],
                                'jewelry_type': jewelry_type,
                                'side': 'left'
                            })
                    
                    # BRACELET - Right wrist (landmark 16)
                    if len(group_landmarks) > 16:
                        right_wrist_landmark = group_landmarks[16]
                        if right_wrist_landmark['visibility'] > 0.5:
                            x = int(right_wrist_landmark['x'] * width)
                            y = int(right_wrist_landmark['y'] * height)
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': landmark_group,
                                'landmark_index': 16,
                                'confidence': right_wrist_landmark['visibility'],
                                'jewelry_type': jewelry_type,
                                'side': 'right'
                            })
                
                elif jewelry_type == 'watch':
                    # WATCH - Left wrist (landmark 15) - same as bracelet
                    if len(group_landmarks) > 15:
                        watch_landmark = group_landmarks[15]
                        if watch_landmark['visibility'] > 0.5:
                            x = int(watch_landmark['x'] * width)
                            y = int(watch_landmark['y'] * height)
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': landmark_group,
                                'landmark_index': 15,
                                'confidence': watch_landmark['visibility'],
                                'jewelry_type': jewelry_type
                            })
                
                elif jewelry_type == 'necklace':
                    # NECKLACE - Use pose landmarks for proper collarbone placement
                    if 'pose' in landmarks and len(landmarks['pose']) > 12:
                        pose_landmarks = landmarks['pose']
                        
                        # Use shoulder landmarks for proper necklace placement
                        left_shoulder = pose_landmarks[11]  # Left shoulder
                        right_shoulder = pose_landmarks[12]  # Right shoulder
                        
                        if left_shoulder['visibility'] > 0.5 and right_shoulder['visibility'] > 0.5:
                            # Calculate midpoint between shoulders
                            x = int((left_shoulder['x'] + right_shoulder['x']) / 2 * width)
                            y = int((left_shoulder['y'] + right_shoulder['y']) / 2 * height)
                            
                            # Move up to higher necklace level (closer to chin)
                            # Necklaces sit higher on the neck, closer to the chin
                            y -= 120  # Move up 120 pixels to higher necklace level
                            
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': 'pose',
                                'landmark_index': '11-12',
                                'confidence': (left_shoulder['visibility'] + right_shoulder['visibility']) / 2,
                                'jewelry_type': jewelry_type
                            })
                    
                    # Fallback to face landmarks if pose landmarks not available
                    elif 'face' in landmarks and len(landmarks['face']) > 200:
                        face_landmarks = landmarks['face']
                        
                        # Use lower face/neck points for necklace placement
                        neck_points = []
                        
                        # Key landmarks for necklace placement (lower face/neck area)
                        neck_landmarks = [172, 397, 18, 200, 175, 199]  # Jaw and neck area points
                        
                        for landmark_idx in neck_landmarks:
                            if landmark_idx < len(face_landmarks):
                                landmark = face_landmarks[landmark_idx]
                                if landmark['visibility'] >= 0.0:
                                    neck_points.append({
                                        'x': landmark['x'] * width,
                                        'y': landmark['y'] * height,
                                        'confidence': landmark['visibility']
                                    })
                        
                        if neck_points:
                            # Calculate center point of neck area
                            avg_x = sum(point['x'] for point in neck_points) / len(neck_points)
                            avg_y = sum(point['y'] for point in neck_points) / len(neck_points)
                            
                            # Adjust Y position to be at higher necklace level (closer to chin)
                            # Move down less to place necklace higher on the neck
                            avg_y += 40  # Move down 40 pixels to higher necklace level
                            
                            positions.append({
                                'x': int(avg_x), 'y': int(avg_y),
                                'landmark_group': 'face',
                                'landmark_index': 'neck_area',
                                'confidence': sum(point['confidence'] for point in neck_points) / len(neck_points),
                                'jewelry_type': jewelry_type,
                                'neck_points_used': len(neck_points)
                            })
                
                elif jewelry_type == 'ring':
                    # RING - Left hand ring finger (landmark 16)
                    if len(group_landmarks) > 16:
                        left_ring_landmark = group_landmarks[16]
                        if left_ring_landmark['visibility'] > 0.5:
                            x = int(left_ring_landmark['x'] * width)
                            y = int(left_ring_landmark['y'] * height)
                            positions.append({
                                'x': x, 'y': y,
                                'landmark_group': landmark_group,
                                'landmark_index': 16,
                                'confidence': left_ring_landmark['visibility'],
                                'jewelry_type': jewelry_type,
                                'side': 'left'
                            })
            
            # Handle right hand ring separately
            if jewelry_type == 'ring' and 'right_hand' in landmarks:
                right_hand_landmarks = landmarks['right_hand']
                if len(right_hand_landmarks) > 16:
                    right_ring_landmark = right_hand_landmarks[16]
                    if right_ring_landmark['visibility'] > 0.5:
                        x = int(right_ring_landmark['x'] * width)
                        y = int(right_ring_landmark['y'] * height)
                        positions.append({
                            'x': x, 'y': y,
                            'landmark_group': 'right_hand',
                            'landmark_index': 16,
                            'confidence': right_ring_landmark['visibility'],
                            'jewelry_type': jewelry_type,
                            'side': 'right'
                        })
        
        except Exception as e:
            print(f"Error calculating placement positions: {str(e)}")
        
        return positions
    
    def calculate_body_scale_factor(self, landmarks: Dict, image_shape: Tuple, jewelry_type: str = 'necklace') -> float:
        """
        Calculate dynamic body scale factor using MediaPipe measurements
        Implements paper's approach for proper scaling
        """
        try:
            height, width = image_shape[:2]
            
            # Initialize dynamic scaling system
            scaling_system = DynamicScalingSystem()
            
            # Create a temporary image for scaling calculation
            temp_image = np.zeros((height, width, 3), dtype=np.uint8)
            
            # Calculate dynamic scale
            scale_info = scaling_system.calculate_dynamic_scale(temp_image, jewelry_type)
            
            if 'scale_factor' in scale_info:
                dynamic_scale = scale_info['scale_factor']
                print(f"Dynamic scale calculated for {jewelry_type}: {dynamic_scale:.3f}")
                return dynamic_scale
            else:
                print(f"Dynamic scaling failed, using fallback for {jewelry_type}")
                return self._get_fallback_scale(jewelry_type, width, height)
                
        except Exception as e:
            print(f"Error calculating dynamic body scale: {str(e)}")
            return self._get_fallback_scale(jewelry_type, image_shape[1], image_shape[0])
    
    def _get_fallback_scale(self, jewelry_type: str, width: int, height: int) -> float:
        """Fallback scale calculation when dynamic scaling fails"""
        base_scale = min(width, height) / 1000
        
        fallback_scales = {
            'necklace': base_scale * 1.5,  # Larger for better coverage
            'earring': base_scale * 0.3,
            'ring': base_scale * 0.2,
            'bracelet': base_scale * 0.6
        }
        
        return fallback_scales.get(jewelry_type, base_scale * 0.4)
        try:
            height, width = image_shape[:2]
            
            # For necklaces, use face landmarks to estimate neck size
            if jewelry_type == 'necklace' and 'face' in landmarks and len(landmarks['face']) > 200:
                face_landmarks = landmarks['face']
                
                # Use multiple neck points for more accurate width calculation
                neck_width_points = []
                
                # Key landmarks for neck width measurement
                width_landmarks = [172, 397, 18, 200]  # Left and right jaw/neck points
                
                for landmark_idx in width_landmarks:
                    if landmark_idx < len(face_landmarks):
                        landmark = face_landmarks[landmark_idx]
                        if landmark['visibility'] >= 0.0:
                            neck_width_points.append({
                                'x': landmark['x'] * width,
                                'y': landmark['y'] * height
                            })
                
                if len(neck_width_points) >= 2:
                    # Calculate average width using multiple points
                    left_points = [p for i, p in enumerate(neck_width_points) if i % 2 == 0]  # Even indices
                    right_points = [p for i, p in enumerate(neck_width_points) if i % 2 == 1]  # Odd indices
                    
                    if left_points and right_points:
                        # Calculate average left and right positions
                        avg_left_x = sum(p['x'] for p in left_points) / len(left_points)
                        avg_right_x = sum(p['x'] for p in right_points) / len(right_points)
                        
                        # Calculate neck width
                        neck_width = abs(avg_right_x - avg_left_x)
                        
                        # Normalize based on image size
                        normalized_width = neck_width / width
                        
                        # Calculate scale factor based on neck size
                        # Target: 0.12 (12% of image width) = scale 1.0 for perfect necklace fit
                        if normalized_width > 0:
                            scale_factor = 0.12 / normalized_width
                            # Clamp between 0.05 and 1.5 for very precise sizing
                            scale_factor = max(0.05, min(1.5, scale_factor))
                            print(f"Precise neck scaling: neck_width={neck_width:.1f}px, normalized={normalized_width:.3f}, scale={scale_factor:.3f}")
                            return scale_factor
                
                # Fallback to single point measurement
                left_jaw = face_landmarks[172] if len(face_landmarks) > 172 else None
                right_jaw = face_landmarks[397] if len(face_landmarks) > 397 else None
                
                if left_jaw and right_jaw and left_jaw['visibility'] >= 0.0 and right_jaw['visibility'] >= 0.0:
                    # Convert to pixel coordinates
                    left_x = left_jaw['x'] * width
                    left_y = left_jaw['y'] * height
                    right_x = right_jaw['x'] * width
                    right_y = right_jaw['y'] * height
                    
                    # Calculate jaw width (neck width approximation)
                    jaw_width = ((right_x - left_x) ** 2 + (right_y - left_y) ** 2) ** 0.5
                    
                    # Normalize based on image size
                    normalized_width = jaw_width / width
                    
                    # Calculate scale factor based on neck size
                    # Target: 0.12 (12% of image width) = scale 1.0 for perfect necklace fit
                    if normalized_width > 0:
                        scale_factor = 0.12 / normalized_width
                        # Clamp between 0.05 and 1.5 for very precise sizing
                        scale_factor = max(0.05, min(1.5, scale_factor))
                        print(f"Fallback neck scaling: jaw_width={jaw_width:.1f}px, normalized={normalized_width:.3f}, scale={scale_factor:.3f}")
                        return scale_factor
            
            # For other jewelry types, use face size estimation
            elif 'face' in landmarks and len(landmarks['face']) > 10:
                face_landmarks = landmarks['face']
                
                # Use face width (landmarks 0 and 16 - left and right face edges)
                left_face = face_landmarks[0] if len(face_landmarks) > 0 else None
                right_face = face_landmarks[16] if len(face_landmarks) > 16 else None
                
                if left_face and right_face and left_face['visibility'] >= 0.0 and right_face['visibility'] >= 0.0:
                    # Convert to pixel coordinates
                    left_x = left_face['x'] * width
                    right_x = right_face['x'] * width
                    
                    # Calculate face width
                    face_width = abs(right_x - left_x)
                    
                    # Normalize based on image size
                    normalized_width = face_width / width
                    
                    # Calculate scale factor based on face size
                    # Target: 0.2 (20% of image width) = scale 1.0
                    if normalized_width > 0:
                        scale_factor = 0.2 / normalized_width
                        # Clamp between 0.2 and 1.5 for reasonable sizes
                        scale_factor = max(0.2, min(1.5, scale_factor))
                        print(f"Face-based scaling: face_width={face_width:.1f}px, normalized={normalized_width:.3f}, scale={scale_factor:.3f}")
                        return scale_factor
            
            # Fallback: use pose landmarks if face landmarks not available
            elif 'pose' in landmarks and len(landmarks['pose']) > 12:
                pose_landmarks = landmarks['pose']
                
                # Calculate shoulder width as fallback
                left_shoulder = pose_landmarks[11]
                right_shoulder = pose_landmarks[12]
                
                if left_shoulder['visibility'] > 0.5 and right_shoulder['visibility'] > 0.5:
                    # Convert to pixel coordinates
                    left_x = left_shoulder['x'] * width
                    left_y = left_shoulder['y'] * height
                    right_x = right_shoulder['x'] * width
                    right_y = right_shoulder['y'] * height
                    
                    # Calculate shoulder width
                    shoulder_width = ((right_x - left_x) ** 2 + (right_y - left_y) ** 2) ** 0.5
                    
                    # Normalize based on image size
                    normalized_width = shoulder_width / width
                    
                    # Calculate scale factor
                    if normalized_width > 0:
                        scale_factor = 0.25 / normalized_width
                        scale_factor = max(0.2, min(1.5, scale_factor))
                        print(f"Shoulder-based scaling: shoulder_width={shoulder_width:.1f}px, normalized={normalized_width:.3f}, scale={scale_factor:.3f}")
                        return scale_factor
            
            # Default scale if no landmarks available
            print(f"No suitable landmarks found for {jewelry_type}, using default scale")
            return 1.0
            
        except Exception as e:
            print(f"Error calculating body scale: {str(e)}")
            return 1.0
    
    def overlay_jewelry(self, image: np.ndarray, jewelry_path: str, 
                       positions: List[Dict], scale_factor: float = None) -> np.ndarray:
        """
        Overlay jewelry image on calculated positions
        """
        try:
            # Load transparent jewelry image
            jewelry_pil = Image.open(jewelry_path)
            
            # Use provided scale factor or calculate based on body size
            if scale_factor is None:
                jewelry_type = positions[0]['jewelry_type'] if positions else 'earring'
                base_scale = self.jewelry_types.get(jewelry_type, {}).get('scale_factor', 0.3)
                
                # Use smart defaults based on jewelry type
                if jewelry_type == 'necklace':
                    body_scale = 0.3  # Very small for necklaces
                elif jewelry_type in ['earring', 'nose_ring', 'bindi']:
                    body_scale = 0.4  # Small for face jewelry
                elif jewelry_type in ['bracelet', 'watch', 'ring']:
                    body_scale = 0.5  # Medium for hand jewelry
                else:
                    body_scale = 0.4  # Default small size
                
                scale_factor = base_scale * body_scale
                
                print(f"Jewelry scaling: {jewelry_type} - base={base_scale:.2f}, body_scale={body_scale:.2f}, final={scale_factor:.2f}")
            else:
                # Use the provided body scale factor
                jewelry_type = positions[0]['jewelry_type'] if positions else 'earring'
                base_scale = self.jewelry_types.get(jewelry_type, {}).get('scale_factor', 0.3)
                scale_factor = base_scale * scale_factor  # scale_factor is actually body_scale here
                
                print(f"Body-based scaling: {jewelry_type} - base={base_scale:.2f}, body_scale={scale_factor/base_scale:.2f}, final={scale_factor:.2f}")
            
            # Resize jewelry
            new_size = (int(jewelry_pil.width * scale_factor), int(jewelry_pil.height * scale_factor))
            jewelry_pil = jewelry_pil.resize(new_size, Image.Resampling.LANCZOS)
            
            # Convert to OpenCV format
            jewelry_cv = cv2.cvtColor(np.array(jewelry_pil), cv2.COLOR_RGBA2BGRA)
            jewelry_h, jewelry_w = jewelry_cv.shape[:2]
            
            # Convert main image to BGRA
            if image.shape[2] == 3:
                image_bgra = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
            else:
                image_bgra = image.copy()
            
            # Place jewelry at each position
            for pos in positions:
                x, y = pos['x'], pos['y']
                
                # Calculate position to center jewelry
                start_x = x - jewelry_w // 2
                start_y = y - jewelry_h // 2
                
                # Ensure jewelry fits within image bounds
                start_x = max(0, min(start_x, image.shape[1] - jewelry_w))
                start_y = max(0, min(start_y, image.shape[0] - jewelry_h))
                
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
    
    def process_jewelry_placement(self, image: np.ndarray, results, 
                                 jewelry_path: str, jewelry_type: str,
                                 remove_bg: bool = True) -> Tuple[np.ndarray, List[Dict]]:
        """
        Complete jewelry placement pipeline
        
        Args:
            image: Input image (BGR format)
            results: MediaPipe results
            jewelry_path: Path to jewelry image
            jewelry_type: Type of jewelry (earring, ring, necklace, etc.)
            remove_bg: Whether to remove background from jewelry image
        
        Returns:
            Tuple of (processed_image, placement_info)
        """
        try:
            # Step 1: Remove background if requested
            if remove_bg and REMBG_AVAILABLE:
                transparent_jewelry = self.remove_background(jewelry_path)
            else:
                transparent_jewelry = jewelry_path
            
            # Step 2: Extract all landmarks
            landmarks = self.extract_all_landmarks(results)
            
            # Step 3: Calculate placement positions
            positions = self.get_placement_position(landmarks, jewelry_type, image.shape[:2])
            
            if not positions:
                print(f"No suitable placement positions found for {jewelry_type}")
                return image, []
            
            # Step 4: Calculate body-based scale factor
            body_scale = self.calculate_body_scale_factor(landmarks, image.shape[:2], jewelry_type)
            
            # Step 5: Overlay jewelry with body-based scaling
            result_image = self.overlay_jewelry(image, transparent_jewelry, positions, body_scale)
            
            # Step 6: Prepare placement info
            placement_info = {
                'jewelry_type': jewelry_type,
                'positions': positions,
                'landmarks_used': len(landmarks),
                'scale_factor': self.jewelry_types.get(jewelry_type, {}).get('scale_factor', 0.3),
                'body_scale_factor': body_scale,
                'final_scale_factor': self.jewelry_types.get(jewelry_type, {}).get('scale_factor', 0.3) * body_scale
            }
            
            print(f"Successfully placed {jewelry_type} at {len(positions)} position(s)")
            for i, pos in enumerate(positions):
                print(f"  Position {i+1}: ({pos['x']}, {pos['y']}) - {pos['landmark_group']} landmark {pos['landmark_index']}")
            
            return result_image, placement_info
            
        except Exception as e:
            print(f"Error in jewelry placement pipeline: {str(e)}")
            return image, []
    
    def save_placement_data(self, placement_info: Dict, output_path: str):
        """
        Save placement data to JSON file
        """
        try:
            data_file = output_path.replace('.jpg', '_placement.json').replace('.png', '_placement.json')
            with open(data_file, 'w') as f:
                json.dump(placement_info, f, indent=2)
            print(f"Placement data saved to: {data_file}")
        except Exception as e:
            print(f"Error saving placement data: {str(e)}")

def main():
    """
    Main function for testing jewelry overlayer
    """
    print("=== JEWELRY OVERLAYER - EXACT MARKER POSITIONING ===")
    print("This system places jewelry at EXACT same positions as visual markers.")
    print("Jewelry will be placed exactly where the jewelry names are displayed.")
    print("\nExample usage:")
    print("  overlayer = JewelryOverlayer()")
    print("  result_image, placement_info = overlayer.process_jewelry_placement(")
    print("      image, results, 'jewelry.jpg', 'earring', remove_bg=True)")
    print("\nSupported jewelry types with EXACT positioning:")
    overlayer = JewelryOverlayer()
    for jewelry_type, config in overlayer.jewelry_types.items():
        landmarks = config['landmarks']
        primary_points = config['primary_points']
        print(f"  - {jewelry_type}: {landmarks} landmarks {primary_points}")
    print("\nPositioning matches pose_detection_image.py markers exactly!")
    print("=" * 60)

if __name__ == "__main__":
    main()
