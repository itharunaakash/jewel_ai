"""
Enhanced Pose Detection System
Uses MediaPipe for pose detection and SAM for prompt-guided mask generation
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Dict, List, Tuple, Optional
import torch
from transformers import pipeline
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedPoseDetector:
    """
    Enhanced pose detection with MediaPipe and SAM integration
    """
    
    def __init__(self, use_sam: bool = True, sam_model: str = "facebook/sam-vit-base"):
        """
        Initialize the pose detector
        
        Args:
            use_sam: Whether to use SAM for segmentation
            sam_model: SAM model to use (base for low-end mode)
        """
        self.use_sam = use_sam
        
        # Initialize MediaPipe pose detection
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,  # Use model_complexity=1 for faster processing
            enable_segmentation=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize SAM for segmentation (low-end mode)
        if use_sam:
            try:
                self.sam = pipeline(
                    "image-segmentation", 
                    model=sam_model,
                    device=0 if torch.cuda.is_available() else -1
                )
                logger.info(f"SAM initialized with model: {sam_model}")
            except Exception as e:
                logger.warning(f"SAM initialization failed: {e}")
                self.use_sam = False
        
        # Jewelry type to body region mapping
        self.jewelry_regions = {
            'necklace': {
                'keypoints': ['LEFT_SHOULDER', 'RIGHT_SHOULDER', 'NOSE'],
                'region': 'upper_torso',
                'description': 'neck, chest, upper torso area'
            },
            'earring': {
                'keypoints': ['LEFT_EAR', 'RIGHT_EAR', 'NOSE'],
                'region': 'head',
                'description': 'ear, head, face area'
            },
            'ring': {
                'keypoints': ['LEFT_WRIST', 'RIGHT_WRIST', 'LEFT_PINKY', 'RIGHT_PINKY'],
                'region': 'hands',
                'description': 'finger, hand, wrist area'
            },
            'bracelet': {
                'keypoints': ['LEFT_WRIST', 'RIGHT_WRIST'],
                'region': 'wrists',
                'description': 'wrist, forearm area'
            },
            'bindi': {
                'keypoints': ['NOSE', 'FOREHEAD'],
                'region': 'forehead',
                'description': 'forehead, face area'
            },
            'nose_ring': {
                'keypoints': ['NOSE'],
                'region': 'nose',
                'description': 'nose area'
            }
        }
    
    def detect_pose_keypoints(self, image: np.ndarray) -> Optional[Dict]:
        """
        Detect pose keypoints using MediaPipe
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary containing keypoints and pose information
        """
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Process the image
            results = self.pose.process(rgb_image)
            
            if results.pose_landmarks:
                # Extract keypoints
                keypoints = {}
                for idx, landmark in enumerate(results.pose_landmarks.landmark):
                    keypoint_name = self.mp_pose.PoseLandmark(idx).name
                    keypoints[keypoint_name] = {
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z,
                        'visibility': landmark.visibility
                    }
                
                return {
                    'keypoints': keypoints,
                    'pose_landmarks': results.pose_landmarks,
                    'segmentation_mask': results.segmentation_mask,
                    'success': True
                }
            else:
                logger.warning("No pose landmarks detected")
                return None
                
        except Exception as e:
            logger.error(f"Error in pose detection: {e}")
            return None
    
    def generate_jewelry_region_mask(self, 
                                   image: np.ndarray, 
                                   jewelry_type: str,
                                   pose_info: Optional[Dict] = None) -> Optional[np.ndarray]:
        """
        Generate mask for jewelry region based on pose and jewelry type
        
        Args:
            image: Input image (BGR format)
            jewelry_type: Type of jewelry (necklace, earring, etc.)
            pose_info: Pose detection results
            
        Returns:
            Binary mask for jewelry region
        """
        try:
            if jewelry_type not in self.jewelry_regions:
                logger.warning(f"Unknown jewelry type: {jewelry_type}")
                return None
            
            region_info = self.jewelry_regions[jewelry_type]
            height, width = image.shape[:2]
            mask = np.zeros((height, width), dtype=np.uint8)
            
            if pose_info and 'keypoints' in pose_info:
                keypoints = pose_info['keypoints']
                
                # Get relevant keypoints for this jewelry type
                relevant_keypoints = []
                for kp_name in region_info['keypoints']:
                    if kp_name in keypoints and keypoints[kp_name]['visibility'] > 0.5:
                        kp = keypoints[kp_name]
                        x = int(kp['x'] * width)
                        y = int(kp['y'] * height)
                        relevant_keypoints.append((x, y))
                
                if relevant_keypoints:
                    # Create region based on keypoints
                    mask = self._create_region_from_keypoints(
                        mask, relevant_keypoints, jewelry_type, width, height
                    )
                else:
                    logger.warning(f"No valid keypoints found for {jewelry_type}")
                    return None
            else:
                # Fallback: create mask based on jewelry type without pose
                mask = self._create_fallback_mask(mask, jewelry_type, width, height)
            
            return mask
            
        except Exception as e:
            logger.error(f"Error generating jewelry region mask: {e}")
            return None
    
    def _create_region_from_keypoints(self, 
                                    mask: np.ndarray, 
                                    keypoints: List[Tuple[int, int]], 
                                    jewelry_type: str,
                                    width: int, 
                                    height: int) -> np.ndarray:
        """
        Create mask region based on keypoints
        """
        if jewelry_type == 'necklace':
            if len(keypoints) >= 2:
                # Create ellipse between shoulders
                left_shoulder = keypoints[0] if keypoints[0][0] < keypoints[1][0] else keypoints[1]
                right_shoulder = keypoints[1] if keypoints[0][0] < keypoints[1][0] else keypoints[0]
                
                center_x = (left_shoulder[0] + right_shoulder[0]) // 2
                center_y = (left_shoulder[1] + right_shoulder[1]) // 2
                
                # Create ellipse for necklace area
                axes_x = abs(right_shoulder[0] - left_shoulder[0]) // 2 + 20
                axes_y = 30
                
                cv2.ellipse(mask, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 255, -1)
        
        elif jewelry_type == 'earring':
            # Create circles around ear keypoints
            for kp in keypoints:
                cv2.circle(mask, kp, 25, 255, -1)
        
        elif jewelry_type == 'ring':
            # Create circles around wrist keypoints
            for kp in keypoints:
                cv2.circle(mask, kp, 15, 255, -1)
        
        elif jewelry_type == 'bracelet':
            # Create rectangles around wrist keypoints
            for kp in keypoints:
                cv2.rectangle(mask, 
                             (kp[0] - 20, kp[1] - 10), 
                             (kp[0] + 20, kp[1] + 10), 
                             255, -1)
        
        elif jewelry_type == 'bindi':
            # Create small circle on forehead
            if keypoints:
                cv2.circle(mask, keypoints[0], 15, 255, -1)
        
        elif jewelry_type == 'nose_ring':
            # Create small circle on nose
            if keypoints:
                cv2.circle(mask, keypoints[0], 10, 255, -1)
        
        return mask
    
    def _create_fallback_mask(self, 
                            mask: np.ndarray, 
                            jewelry_type: str, 
                            width: int, 
                            height: int) -> np.ndarray:
        """
        Create fallback mask when pose detection fails
        """
        if jewelry_type == 'necklace':
            # Center upper torso area
            center_x, center_y = width // 2, height // 3
            cv2.ellipse(mask, (center_x, center_y), (width // 4, 30), 0, 0, 360, 255, -1)
        
        elif jewelry_type == 'earring':
            # Left and right ear areas
            cv2.circle(mask, (width // 4, height // 4), 25, 255, -1)
            cv2.circle(mask, (3 * width // 4, height // 4), 25, 255, -1)
        
        elif jewelry_type == 'ring':
            # Hand areas
            cv2.circle(mask, (width // 4, 3 * height // 4), 15, 255, -1)
            cv2.circle(mask, (3 * width // 4, 3 * height // 4), 15, 255, -1)
        
        elif jewelry_type == 'bracelet':
            # Wrist areas
            cv2.rectangle(mask, (width // 4 - 20, 3 * height // 4 - 10), 
                         (width // 4 + 20, 3 * height // 4 + 10), 255, -1)
            cv2.rectangle(mask, (3 * width // 4 - 20, 3 * height // 4 - 10), 
                         (3 * width // 4 + 20, 3 * height // 4 + 10), 255, -1)
        
        elif jewelry_type == 'bindi':
            # Forehead center
            cv2.circle(mask, (width // 2, height // 4), 15, 255, -1)
        
        elif jewelry_type == 'nose_ring':
            # Nose center
            cv2.circle(mask, (width // 2, height // 2), 10, 255, -1)
        
        return mask
    
    def generate_sam_mask(self, 
                         image: np.ndarray, 
                         prompt: str,
                         jewelry_type: str) -> Optional[np.ndarray]:
        """
        Generate mask using SAM with prompt guidance
        
        Args:
            image: Input image (BGR format)
            prompt: Text prompt for mask generation
            jewelry_type: Type of jewelry
            
        Returns:
            Binary mask from SAM
        """
        if not self.use_sam:
            logger.warning("SAM not available, using fallback method")
            return self.generate_jewelry_region_mask(image, jewelry_type)
        
        try:
            # Convert BGR to RGB for SAM
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Create enhanced prompt
            region_info = self.jewelry_regions.get(jewelry_type, {})
            enhanced_prompt = f"{prompt}, {region_info.get('description', jewelry_type)}"
            
            # Use SAM for segmentation
            results = self.sam(rgb_image, prompt=enhanced_prompt)
            
            if results and len(results) > 0:
                # Get the first (most confident) mask
                mask = results[0]['mask']
                
                # Convert to binary mask
                mask = (mask > 0.5).astype(np.uint8) * 255
                
                # Resize to match input image
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
                
                return mask
            else:
                logger.warning("SAM did not generate any masks")
                return None
                
        except Exception as e:
            logger.error(f"Error in SAM mask generation: {e}")
            return None
    
    def create_pose_control_image(self, 
                                 image: np.ndarray, 
                                 pose_info: Dict) -> np.ndarray:
        """
        Create pose control image for ControlNet
        
        Args:
            image: Input image
            pose_info: Pose detection results
            
        Returns:
            Pose control image
        """
        try:
            height, width = image.shape[:2]
            pose_img = np.zeros((height, width, 3), dtype=np.uint8)
            
            if 'keypoints' in pose_info:
                keypoints = pose_info['keypoints']
                
                # Draw pose skeleton
                self._draw_pose_skeleton(pose_img, keypoints, width, height)
            
            return pose_img
            
        except Exception as e:
            logger.error(f"Error creating pose control image: {e}")
            return np.zeros_like(image)
    
    def _draw_pose_skeleton(self, 
                           pose_img: np.ndarray, 
                           keypoints: Dict, 
                           width: int, 
                           height: int):
        """
        Draw pose skeleton on the image
        """
        # Define pose connections (simplified)
        connections = [
            ('LEFT_SHOULDER', 'RIGHT_SHOULDER'),
            ('LEFT_SHOULDER', 'LEFT_ELBOW'),
            ('LEFT_ELBOW', 'LEFT_WRIST'),
            ('RIGHT_SHOULDER', 'RIGHT_ELBOW'),
            ('RIGHT_ELBOW', 'RIGHT_WRIST'),
            ('LEFT_SHOULDER', 'NOSE'),
            ('RIGHT_SHOULDER', 'NOSE'),
        ]
        
        # Draw keypoints
        for kp_name, kp_data in keypoints.items():
            if kp_data['visibility'] > 0.5:
                x = int(kp_data['x'] * width)
                y = int(kp_data['y'] * height)
                cv2.circle(pose_img, (x, y), 5, (255, 255, 255), -1)
        
        # Draw connections
        for start_kp, end_kp in connections:
            if (start_kp in keypoints and end_kp in keypoints and
                keypoints[start_kp]['visibility'] > 0.5 and 
                keypoints[end_kp]['visibility'] > 0.5):
                
                start_x = int(keypoints[start_kp]['x'] * width)
                start_y = int(keypoints[start_kp]['y'] * height)
                end_x = int(keypoints[end_kp]['x'] * width)
                end_y = int(keypoints[end_kp]['y'] * height)
                
                cv2.line(pose_img, (start_x, start_y), (end_x, end_y), (255, 255, 255), 2)
    
    def cleanup(self):
        """
        Clean up resources
        """
        if hasattr(self, 'pose'):
            self.pose.close()
        if hasattr(self, 'sam'):
            del self.sam
