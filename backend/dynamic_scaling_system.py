"""
Dynamic Scaling System Implementation
Implements the "Shining Yourself" paper's dynamic scaling approach
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class DynamicScalingSystem:
    """
    Dynamic scaling system implementing paper's approach
    Calculates optimal scale based on body proportions
    """
    
    def __init__(self):
        # Initialize MediaPipe
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_face = mp.solutions.face_mesh
        
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=True,
            min_detection_confidence=0.5
        )
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            min_detection_confidence=0.5
        )
        
        self.face = self.mp_face.FaceMesh(
            static_image_mode=True,
            min_detection_confidence=0.5
        )
        
        # Reference measurements (in pixels for 1000px reference image)
        self.reference_measurements = {
            'necklace': {
                'shoulder_width': 200,  # Reference shoulder width
                'neck_circumference': 150,  # Reference neck circumference
                'coverage_ratio': 0.8  # How much of neck to cover
            },
            'earring': {
                'ear_size': 30,  # Reference ear size
                'face_width': 120,  # Reference face width
                'coverage_ratio': 0.3
            },
            'ring': {
                'finger_width': 15,  # Reference finger width
                'hand_size': 80,  # Reference hand size
                'coverage_ratio': 0.4
            },
            'bracelet': {
                'wrist_circumference': 60,  # Reference wrist circumference
                'arm_width': 40,  # Reference arm width
                'coverage_ratio': 0.7
            }
        }
    
    def calculate_dynamic_scale(self, image: np.ndarray, jewelry_type: str) -> Dict:
        """
        Calculate dynamic scale based on body proportions
        Implements paper's approach using MediaPipe landmarks
        """
        try:
            height, width = image.shape[:2]
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Get body measurements
            measurements = self._extract_body_measurements(rgb_image, jewelry_type)
            
            if not measurements:
                logger.warning(f"No measurements found for {jewelry_type}, using fallback")
                return self._get_fallback_scale(jewelry_type, width, height)
            
            # Calculate dynamic scale
            reference = self.reference_measurements[jewelry_type]
            scale_info = self._calculate_scale_from_measurements(
                measurements, reference, width, height, jewelry_type
            )
            
            logger.info(f"Dynamic scale calculated for {jewelry_type}: {scale_info}")
            return scale_info
            
        except Exception as e:
            logger.error(f"Error calculating dynamic scale: {e}")
            return self._get_fallback_scale(jewelry_type, image.shape[1], image.shape[0])
    
    def _extract_body_measurements(self, rgb_image: np.ndarray, jewelry_type: str) -> Optional[Dict]:
        """Extract body measurements using MediaPipe landmarks"""
        
        measurements = {}
        
        if jewelry_type == 'necklace':
            # Extract neck and shoulder measurements
            results = self.pose.process(rgb_image)
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                # Shoulder width
                left_shoulder = landmarks[self.mp_pose.PoseLandmark.LEFT_SHOULDER]
                right_shoulder = landmarks[self.mp_pose.PoseLandmark.RIGHT_SHOULDER]
                shoulder_width = abs(left_shoulder.x - right_shoulder.x) * rgb_image.shape[1]
                
                # Neck area estimation
                neck_y = (left_shoulder.y + right_shoulder.y) / 2
                neck_width = shoulder_width * 0.6  # Estimate neck as 60% of shoulder width
                
                measurements = {
                    'shoulder_width': shoulder_width,
                    'neck_width': neck_width,
                    'neck_y': neck_y,
                    'left_shoulder': (left_shoulder.x, left_shoulder.y),
                    'right_shoulder': (right_shoulder.x, right_shoulder.y)
                }
                
        elif jewelry_type == 'earring':
            # Extract ear and face measurements
            results = self.face.process(rgb_image)
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                
                # Ear positions
                left_ear = landmarks[234]  # Left ear
                right_ear = landmarks[454]  # Right ear
                
                # Face width
                face_left = landmarks[234]
                face_right = landmarks[454]
                face_width = abs(face_left.x - face_right.x) * rgb_image.shape[1]
                
                # Ear size estimation
                ear_size = face_width * 0.25  # Estimate ear as 25% of face width
                
                measurements = {
                    'face_width': face_width,
                    'ear_size': ear_size,
                    'left_ear': (left_ear.x, left_ear.y),
                    'right_ear': (right_ear.x, right_ear.y)
                }
                
        elif jewelry_type == 'ring':
            # Extract finger measurements
            results = self.hands.process(rgb_image)
            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0].landmark
                
                # Ring finger base
                ring_finger_base = landmarks[13]
                ring_finger_tip = landmarks[16]
                
                # Finger width estimation
                finger_length = abs(ring_finger_tip.y - ring_finger_base.y) * rgb_image.shape[0]
                finger_width = finger_length * 0.15  # Estimate width as 15% of length
                
                measurements = {
                    'finger_width': finger_width,
                    'finger_length': finger_length,
                    'ring_position': (ring_finger_base.x, ring_finger_base.y)
                }
                
        elif jewelry_type == 'bracelet':
            # Extract wrist measurements
            results = self.hands.process(rgb_image)
            if results.multi_hand_landmarks:
                landmarks = results.multi_hand_landmarks[0].landmark
                
                # Wrist position
                wrist = landmarks[0]
                
                # Wrist circumference estimation
                hand_width = abs(landmarks[5].x - landmarks[17].x) * rgb_image.shape[1]
                wrist_circumference = hand_width * 0.7  # Estimate wrist as 70% of hand width
                
                measurements = {
                    'wrist_circumference': wrist_circumference,
                    'hand_width': hand_width,
                    'wrist_position': (wrist.x, wrist.y)
                }
        
        return measurements if measurements else None
    
    def _calculate_scale_from_measurements(self, measurements: Dict, reference: Dict, 
                                        image_width: int, image_height: int, 
                                        jewelry_type: str) -> Dict:
        """Calculate scale based on measurements and reference values"""
        
        # Normalize measurements to reference image size (1000px)
        scale_factor = 1000 / max(image_width, image_height)
        
        if jewelry_type == 'necklace':
            # Calculate scale based on neck width
            actual_neck_width = measurements['neck_width'] * scale_factor
            reference_neck_width = reference['neck_width']
            
            # Scale factor for necklace
            scale = actual_neck_width / reference_neck_width
            
            # Apply coverage ratio
            coverage_scale = scale * reference['coverage_ratio']
            
            # Calculate mask dimensions
            mask_width = int(actual_neck_width * reference['coverage_ratio'])
            mask_height = int(mask_width * 0.6)  # Elliptical shape
            
            return {
                'scale_factor': max(0.5, min(2.0, coverage_scale)),  # Clamp between 0.5 and 2.0
                'mask_width': mask_width,
                'mask_height': mask_height,
                'coverage_ratio': reference['coverage_ratio'],
                'measurements': measurements,
                'reference': reference
            }
            
        elif jewelry_type == 'earring':
            # Calculate scale based on ear size
            actual_ear_size = measurements['ear_size'] * scale_factor
            reference_ear_size = reference['ear_size']
            
            scale = actual_ear_size / reference_ear_size
            coverage_scale = scale * reference['coverage_ratio']
            
            mask_size = int(actual_ear_size * reference['coverage_ratio'])
            
            return {
                'scale_factor': max(0.3, min(1.5, coverage_scale)),
                'mask_size': mask_size,
                'coverage_ratio': reference['coverage_ratio'],
                'measurements': measurements,
                'reference': reference
            }
            
        elif jewelry_type == 'ring':
            # Calculate scale based on finger width
            actual_finger_width = measurements['finger_width'] * scale_factor
            reference_finger_width = reference['finger_width']
            
            scale = actual_finger_width / reference_finger_width
            coverage_scale = scale * reference['coverage_ratio']
            
            mask_size = int(actual_finger_width * reference['coverage_ratio'])
            
            return {
                'scale_factor': max(0.2, min(1.0, coverage_scale)),
                'mask_size': mask_size,
                'coverage_ratio': reference['coverage_ratio'],
                'measurements': measurements,
                'reference': reference
            }
            
        elif jewelry_type == 'bracelet':
            # Calculate scale based on wrist circumference
            actual_wrist_circumference = measurements['wrist_circumference'] * scale_factor
            reference_wrist_circumference = reference['wrist_circumference']
            
            scale = actual_wrist_circumference / reference_wrist_circumference
            coverage_scale = scale * reference['coverage_ratio']
            
            mask_width = int(actual_wrist_circumference * reference['coverage_ratio'])
            mask_height = int(mask_width * 0.3)  # Elliptical shape
            
            return {
                'scale_factor': max(0.4, min(1.8, coverage_scale)),
                'mask_width': mask_width,
                'mask_height': mask_height,
                'coverage_ratio': reference['coverage_ratio'],
                'measurements': measurements,
                'reference': reference
            }
        
        return self._get_fallback_scale(jewelry_type, image_width, image_height)
    
    def _get_fallback_scale(self, jewelry_type: str, image_width: int, image_height: int) -> Dict:
        """Fallback scale calculation when measurements fail"""
        
        # Base scale on image size
        base_scale = min(image_width, image_height) / 1000
        
        fallback_scales = {
            'necklace': base_scale * 0.8,  # Larger for better coverage
            'earring': base_scale * 0.3,
            'ring': base_scale * 0.2,
            'bracelet': base_scale * 0.6
        }
        
        return {
            'scale_factor': fallback_scales.get(jewelry_type, base_scale * 0.4),
            'fallback_used': True,
            'base_scale': base_scale
        }
    
    def generate_dynamic_mask(self, image: np.ndarray, jewelry_type: str, 
                            scale_info: Dict) -> np.ndarray:
        """Generate mask with dynamic scaling"""
        
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        
        try:
            if jewelry_type == 'necklace':
                measurements = scale_info['measurements']
                
                # Create elliptical mask for necklace
                center_x = int((measurements['left_shoulder'][0] + measurements['right_shoulder'][0]) / 2 * width)
                center_y = int(measurements['neck_y'] * height)
                
                mask_width = scale_info['mask_width']
                mask_height = scale_info['mask_height']
                
                cv2.ellipse(mask, (center_x, center_y), 
                           (mask_width // 2, mask_height // 2), 0, 0, 360, 255, -1)
                
            elif jewelry_type == 'earring':
                measurements = scale_info['measurements']
                mask_size = scale_info['mask_size']
                
                # Create circular masks for both ears
                for ear_pos in ['left_ear', 'right_ear']:
                    if ear_pos in measurements:
                        x = int(measurements[ear_pos][0] * width)
                        y = int(measurements[ear_pos][1] * height)
                        cv2.circle(mask, (x, y), mask_size // 2, 255, -1)
                        
            elif jewelry_type == 'ring':
                measurements = scale_info['measurements']
                mask_size = scale_info['mask_size']
                
                x = int(measurements['ring_position'][0] * width)
                y = int(measurements['ring_position'][1] * height)
                cv2.circle(mask, (x, y), mask_size // 2, 255, -1)
                
            elif jewelry_type == 'bracelet':
                measurements = scale_info['measurements']
                
                x = int(measurements['wrist_position'][0] * width)
                y = int(measurements['wrist_position'][1] * height)
                
                mask_width = scale_info['mask_width']
                mask_height = scale_info['mask_height']
                
                cv2.ellipse(mask, (x, y), 
                           (mask_width // 2, mask_height // 2), 0, 0, 360, 255, -1)
            
            return mask
            
        except Exception as e:
            logger.error(f"Error generating dynamic mask: {e}")
            return mask

def test_dynamic_scaling():
    """Test the dynamic scaling system"""
    
    print("=" * 60)
    print("TESTING DYNAMIC SCALING SYSTEM")
    print("Implementing Paper's Dynamic Scaling Approach")
    print("=" * 60)
    
    # Initialize dynamic scaling system
    scaling_system = DynamicScalingSystem()
    
    # Test with user's image
    image_path = "images/user/face.png"
    
    if not os.path.exists(image_path):
        print(f"[ERROR] Image not found: {image_path}")
        return
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print("[ERROR] Failed to load image")
        return
    
    print(f"[INFO] Image shape: {image.shape}")
    
    # Test different jewelry types
    jewelry_types = ['necklace', 'earring', 'ring', 'bracelet']
    
    for jewelry_type in jewelry_types:
        print(f"\n--- Testing {jewelry_type} ---")
        
        # Calculate dynamic scale
        scale_info = scaling_system.calculate_dynamic_scale(image, jewelry_type)
        
        print(f"Scale factor: {scale_info['scale_factor']:.3f}")
        if 'mask_width' in scale_info:
            print(f"Mask dimensions: {scale_info['mask_width']}x{scale_info['mask_height']}")
        if 'mask_size' in scale_info:
            print(f"Mask size: {scale_info['mask_size']}")
        if 'fallback_used' in scale_info:
            print("Fallback scale used")
        
        # Generate dynamic mask
        mask = scaling_system.generate_dynamic_mask(image, jewelry_type, scale_info)
        mask_area = np.sum(mask > 0)
        print(f"Mask area: {mask_area:,} pixels")
        
        # Save mask for inspection
        cv2.imwrite(f"dynamic_{jewelry_type}_mask.jpg", mask)
        print(f"Dynamic mask saved: dynamic_{jewelry_type}_mask.jpg")
    
    print("\n" + "=" * 60)
    print("DYNAMIC SCALING TEST COMPLETED!")
    print("Scale factors now adapt to body proportions")
    print("=" * 60)

if __name__ == "__main__":
    import os
    test_dynamic_scaling()
