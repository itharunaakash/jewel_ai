"""
Enhanced Masking System implementing "Shining Yourself" paper techniques
Implements reference ornament mask, iterative refinement, and attention guidance
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import requests
import base64
from PIL import Image
import io
import logging
from transformers import pipeline
import mediapipe as mp
from dynamic_scaling_system import DynamicScalingSystem
from clip_embedding_extractor import CLIPEmbeddingExtractor
from referencenet_extractor import ReferenceNetExtractor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MaskRefinementMLP(nn.Module):
    """
    MLP for iterative mask refinement as described in the paper
    """
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, model_features: torch.Tensor, ornament_features: torch.Tensor, 
                prev_mask: torch.Tensor) -> torch.Tensor:
        """
        Predict refined mask based on features and previous mask
        
        Args:
            model_features: U-Net features from model image
            ornament_features: U-Net features from ornament image  
            prev_mask: Previous predicted mask
            
        Returns:
            Refined binary mask
        """
        # Flatten features and concatenate
        model_flat = model_features.view(model_features.size(0), -1)
        ornament_flat = ornament_features.view(ornament_features.size(0), -1)
        
        # Ensure mask is flattened to match model features
        mask_flat = prev_mask.view(prev_mask.size(0), -1)
        
        # Pad or truncate features to match mask size
        if model_flat.size(1) != mask_flat.size(1):
            if model_flat.size(1) < mask_flat.size(1):
                # Pad model features
                padding = torch.zeros(model_flat.size(0), mask_flat.size(1) - model_flat.size(1))
                model_flat = torch.cat([model_flat, padding], dim=1)
            else:
                # Truncate model features
                model_flat = model_flat[:, :mask_flat.size(1)]
        
        if ornament_flat.size(1) != mask_flat.size(1):
            if ornament_flat.size(1) < mask_flat.size(1):
                # Pad ornament features
                padding = torch.zeros(ornament_flat.size(0), mask_flat.size(1) - ornament_flat.size(1))
                ornament_flat = torch.cat([ornament_flat, padding], dim=1)
            else:
                # Truncate ornament features
                ornament_flat = ornament_flat[:, :mask_flat.size(1)]
        
        # Apply mask to model features
        masked_model = model_flat * mask_flat
        
        # Concatenate features
        combined_features = torch.cat([masked_model, ornament_flat], dim=-1)
        
        # Predict mask
        mask_pred = self.mlp(combined_features)
        
        return mask_pred.view(prev_mask.shape)

class EnhancedMaskingSystem:
    """
    Enhanced masking system implementing paper's techniques
    """
    
    def __init__(self, sd_api_url: str = "http://10.100.20.76:7860", use_sam: bool = True):
        self.sd_api_url = sd_api_url
        self.use_sam = use_sam
        
        # Initialize SAM for reference ornament mask extraction
        if use_sam:
            try:
                self.sam = pipeline(
                    "image-segmentation", 
                    model="facebook/sam-vit-base",
                    device=-1  # CPU for 7GB RAM constraint
                )
                logger.info("SAM initialized for ornament mask extraction")
            except Exception as e:
                logger.warning(f"SAM initialization failed: {e}")
                self.use_sam = False
        
        # Initialize MediaPipe for pose detection
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=True,
            min_detection_confidence=0.5
        )
        
        # Initialize mask refinement MLP
        self.mask_mlp = MaskRefinementMLP()
        
        # Initialize dynamic scaling system
        self.dynamic_scaling = DynamicScalingSystem()
        
        # Initialize CLIP embedding extractor
        self.clip_extractor = CLIPEmbeddingExtractor()
        
        # Initialize ReferenceNet extractor
        self.referencenet = ReferenceNetExtractor(sd_api_url)
        
        # API endpoints
        self.api_endpoints = {
            'img2img': f"{sd_api_url}/sdapi/v1/img2img",
            'controlnet_img2img': f"{sd_api_url}/controlnet/img2img"
        }
    
    def extract_reference_ornament_mask(self, ornament_image: np.ndarray, 
                                      jewelry_type: str) -> Optional[np.ndarray]:
        """
        Extract reference ornament mask (M_o) using SAM
        
        Args:
            ornament_image: Reference ornament image
            jewelry_type: Type of jewelry
            
        Returns:
            Binary mask isolating the ornament
        """
        try:
            if not self.use_sam:
                logger.warning("SAM not available, using fallback method")
                return self._fallback_ornament_mask(ornament_image, jewelry_type)
            
            # Convert BGR to RGB for SAM
            rgb_image = cv2.cvtColor(ornament_image, cv2.COLOR_BGR2RGB)
            
            # Create jewelry-specific prompts
            jewelry_prompts = {
                'necklace': 'necklace, jewelry, pendant, chain',
                'earring': 'earring, jewelry, ear accessory',
                'ring': 'ring, jewelry, finger ring, band',
                'bracelet': 'bracelet, jewelry, wrist band, bangle',
                'bindi': 'bindi, forehead decoration, dot',
                'nose_ring': 'nose ring, nose jewelry, piercing'
            }
            
            prompt = jewelry_prompts.get(jewelry_type, 'jewelry')
            
            # Use SAM for segmentation
            results = self.sam(rgb_image, prompt=prompt)
            
            if results and len(results) > 0:
                # Get the most confident mask
                best_mask = max(results, key=lambda x: x['score'])
                mask = best_mask['mask']
                
                # Convert to binary mask
                mask = (mask > 0.5).astype(np.uint8) * 255
                
                # Resize to match input image
                mask = cv2.resize(mask, (ornament_image.shape[1], ornament_image.shape[0]))
                
                logger.info(f"Reference ornament mask extracted for {jewelry_type}")
                return mask
            else:
                logger.warning("SAM did not generate any masks")
                return self._fallback_ornament_mask(ornament_image, jewelry_type)
                
        except Exception as e:
            logger.error(f"Error extracting reference ornament mask: {e}")
            return self._fallback_ornament_mask(ornament_image, jewelry_type)
    
    def _fallback_ornament_mask(self, ornament_image: np.ndarray, 
                               jewelry_type: str) -> np.ndarray:
        """
        Fallback method for ornament mask extraction using background removal
        """
        try:
            # Simple background removal using color thresholding
            hsv = cv2.cvtColor(ornament_image, cv2.COLOR_BGR2HSV)
            
            # Create mask for non-white/light backgrounds
            lower_bound = np.array([0, 0, 0])
            upper_bound = np.array([180, 255, 240])
            
            mask = cv2.inRange(hsv, lower_bound, upper_bound)
            
            # Apply morphological operations to clean up
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            logger.info(f"Fallback ornament mask created for {jewelry_type}")
            return mask
            
        except Exception as e:
            logger.error(f"Error in fallback ornament mask: {e}")
            # Return center region mask as last resort
            h, w = ornament_image.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(mask, (w//2, h//2), (w//4, h//4), 0, 0, 360, 255, -1)
            return mask
    
    def generate_coarse_bounding_mask(self, model_image: np.ndarray, 
                                    jewelry_type: str) -> Optional[np.ndarray]:
        """
        Generate coarse bounding box mask (M_b) using dynamic scaling
        Implements paper's approach with MediaPipe pose detection
        """
        try:
            logger.info(f"Generating dynamic coarse bounding mask for {jewelry_type}")
            
            # Calculate dynamic scale based on body proportions
            scale_info = self.dynamic_scaling.calculate_dynamic_scale(model_image, jewelry_type)
            
            # Generate dynamic mask
            mask = self.dynamic_scaling.generate_dynamic_mask(model_image, jewelry_type, scale_info)
            
            if np.sum(mask > 0) > 0:
                # Apply soft edge feathering for natural integration
                feathered_mask = self._apply_soft_edges(mask, feather_radius=15)
                logger.info(f"Dynamic coarse bounding mask generated for {jewelry_type}")
                logger.info(f"Scale factor: {scale_info['scale_factor']:.3f}")
                logger.info(f"Mask area: {np.sum(mask > 0):,} pixels")
                logger.info(f"Soft edges applied for natural integration")
                return feathered_mask
            else:
                logger.warning("Dynamic mask generation failed, using fallback")
                fallback_mask = self._create_fallback_mask(model_image, jewelry_type)
                return self._apply_soft_edges(fallback_mask, feather_radius=15)
            
        except Exception as e:
            logger.error(f"Error generating dynamic coarse bounding mask: {e}")
            return self._create_fallback_mask(model_image, jewelry_type)
    
    def iterative_mask_refinement(self, model_image: np.ndarray, 
                                 ornament_image: np.ndarray,
                                 coarse_mask: np.ndarray,
                                 reference_mask: np.ndarray,
                                 jewelry_type: str,
                                 num_timesteps: int = 20) -> np.ndarray:
        """
        Implement iterative mask refinement over diffusion timesteps
        
        Args:
            model_image: Model image
            ornament_image: Ornament image
            coarse_mask: Initial coarse mask (M_b)
            reference_mask: Reference ornament mask (M_o)
            jewelry_type: Type of jewelry
            num_timesteps: Number of refinement timesteps
            
        Returns:
            Refined wearing mask (M_p^T)
        """
        try:
            logger.info(f"Starting iterative mask refinement for {jewelry_type}")
            
            # Initialize predicted mask with coarse mask
            predicted_mask = coarse_mask.copy()
            
            # Simulate diffusion timesteps
            for t in range(num_timesteps):
                # Calculate alpha_t (linear progression from 0 to 1)
                alpha_t = t / (num_timesteps - 1) if num_timesteps > 1 else 1.0
                
                # Extract features (simplified - using image patches)
                model_features = self._extract_image_features(model_image, predicted_mask)
                ornament_features = self._extract_image_features(ornament_image, reference_mask)
                
                # Convert to tensors
                model_tensor = torch.tensor(model_features, dtype=torch.float32).unsqueeze(0)
                ornament_tensor = torch.tensor(ornament_features, dtype=torch.float32).unsqueeze(0)
                mask_tensor = torch.tensor(predicted_mask / 255.0, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                
                # Predict refined mask using MLP
                refined_mask_tensor = self.mask_mlp(model_tensor, ornament_tensor, mask_tensor)
                
                # Convert back to numpy
                refined_mask = (refined_mask_tensor.squeeze().detach().numpy() * 255).astype(np.uint8)
                
                # Blend with previous mask
                predicted_mask = alpha_t * refined_mask + (1 - alpha_t) * predicted_mask
                
                # Apply morphological smoothing
                predicted_mask = self._smooth_mask(predicted_mask)
                
                logger.debug(f"Timestep {t+1}/{num_timesteps}, alpha_t={alpha_t:.3f}")
            
            logger.info("Iterative mask refinement completed")
            return predicted_mask
            
        except Exception as e:
            logger.error(f"Error in iterative mask refinement: {e}")
            return coarse_mask
    
    def apply_attention_guidance(self, model_image: np.ndarray, 
                               reference_mask: np.ndarray,
                               jewelry_type: str) -> np.ndarray:
        """
        Apply attention-guided masking for geometric detail preservation
        Enhanced version using U-Net attention simulation and multi-scale processing
        
        Args:
            model_image: Model image
            reference_mask: Reference ornament mask
            jewelry_type: Type of jewelry
            
        Returns:
            Attention-guided mask
        """
        try:
            logger.info(f"Applying enhanced attention guidance for {jewelry_type}")
            
            # Multi-scale attention processing (simulating multiple U-Net layers)
            attention_masks = []
            scales = [64, 32, 16]  # Different resolution scales
            
            for scale in scales:
                # Resize images to current scale
                model_resized = cv2.resize(model_image, (scale, scale))
                ref_mask_resized = cv2.resize(reference_mask, (scale, scale))
                
                # Extract features at this scale
                attention_mask_scale = self._extract_attention_at_scale(
                    model_resized, ref_mask_resized, scale
                )
                
                # Upsample back to original size
                attention_mask_upsampled = cv2.resize(attention_mask_scale, 
                                                     (model_image.shape[1], model_image.shape[0]))
                attention_masks.append(attention_mask_upsampled)
            
            # Combine multi-scale attention masks (paper's averaging approach)
            final_attention_mask = np.mean(attention_masks, axis=0).astype(np.uint8)
            
            # Apply reference mask constraint
            ref_mask_final = cv2.resize(reference_mask, (model_image.shape[1], model_image.shape[0]))
            final_attention_mask = cv2.bitwise_and(final_attention_mask, ref_mask_final)
            
            # Apply morphological operations for smoothness
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            final_attention_mask = cv2.morphologyEx(final_attention_mask, cv2.MORPH_CLOSE, kernel)
            
            logger.info("Enhanced attention guidance applied")
            return final_attention_mask
            
        except Exception as e:
            logger.error(f"Error applying enhanced attention guidance: {e}")
            return reference_mask
    
    def _extract_attention_at_scale(self, model_image: np.ndarray, 
                                  reference_mask: np.ndarray, 
                                  scale: int) -> np.ndarray:
        """
        Extract attention-like features at a specific scale
        Simulates U-Net attention layer processing
        
        Args:
            model_image: Resized model image
            reference_mask: Resized reference mask
            scale: Current processing scale
            
        Returns:
            Attention mask at this scale
        """
        try:
            # Convert to different color spaces for feature extraction
            gray = cv2.cvtColor(model_image, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(model_image, cv2.COLOR_BGR2HSV)
            
            # Edge detection (simulating attention to boundaries)
            edges = cv2.Canny(gray, 30, 100)
            
            # Texture analysis (simulating attention to patterns)
            texture = cv2.Laplacian(gray, cv2.CV_64F)
            texture = np.absolute(texture).astype(np.uint8)
            
            # Color gradient analysis
            color_grad = cv2.Sobel(hsv[:,:,0], cv2.CV_64F, 1, 1, ksize=3)
            color_grad = np.absolute(color_grad).astype(np.uint8)
            
            # Combine features (simulating attention map combination)
            combined_features = cv2.addWeighted(edges, 0.4, texture, 0.3, 0)
            combined_features = cv2.addWeighted(combined_features, 0.7, color_grad, 0.3, 0)
            
            # Apply reference mask constraint
            attention_mask = cv2.bitwise_and(combined_features, reference_mask)
            
            # Normalize to 0-255 range
            attention_mask = cv2.normalize(attention_mask, None, 0, 255, cv2.NORM_MINMAX)
            
            return attention_mask
            
        except Exception as e:
            logger.error(f"Error extracting attention at scale {scale}: {e}")
            return np.zeros((scale, scale), dtype=np.uint8)
    
    def _get_relevant_keypoints(self, pose_landmarks, jewelry_type: str) -> List[Tuple[int, int]]:
        """Get relevant keypoints for jewelry type"""
        jewelry_keypoints = {
            'necklace': [self.mp_pose.PoseLandmark.LEFT_SHOULDER, 
                        self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
                        self.mp_pose.PoseLandmark.NOSE],
            'earring': [self.mp_pose.PoseLandmark.LEFT_EAR, 
                       self.mp_pose.PoseLandmark.RIGHT_EAR],
            'ring': [self.mp_pose.PoseLandmark.LEFT_WRIST, 
                    self.mp_pose.PoseLandmark.RIGHT_WRIST],
            'bracelet': [self.mp_pose.PoseLandmark.LEFT_WRIST, 
                        self.mp_pose.PoseLandmark.RIGHT_WRIST],
            'bindi': [self.mp_pose.PoseLandmark.NOSE],
            'nose_ring': [self.mp_pose.PoseLandmark.NOSE]
        }
        
        keypoint_indices = jewelry_keypoints.get(jewelry_type, [])
        keypoints = []
        
        for idx in keypoint_indices:
            landmark = pose_landmarks.landmark[idx]
            if landmark.visibility > 0.5:
                keypoints.append((int(landmark.x * 1000), int(landmark.y * 1000)))  # Scale for processing
        
        return keypoints
    
    def _create_region_from_keypoints(self, mask: np.ndarray, keypoints: List[Tuple[int, int]], 
                                    jewelry_type: str, width: int, height: int) -> np.ndarray:
        """Create mask region from keypoints"""
        if jewelry_type == 'necklace' and len(keypoints) >= 2:
            # Create ellipse between shoulders
            left_shoulder = keypoints[0] if keypoints[0][0] < keypoints[1][0] else keypoints[1]
            right_shoulder = keypoints[1] if keypoints[0][0] < keypoints[1][0] else keypoints[0]
            
            center_x = (left_shoulder[0] + right_shoulder[0]) // 2
            center_y = (left_shoulder[1] + right_shoulder[1]) // 2
            
            axes_x = abs(right_shoulder[0] - left_shoulder[0]) // 2 + 20
            axes_y = 30
            
            cv2.ellipse(mask, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 255, -1)
        
        elif jewelry_type == 'earring':
            for kp in keypoints:
                cv2.circle(mask, kp, 25, 255, -1)
        
        elif jewelry_type == 'ring':
            for kp in keypoints:
                cv2.circle(mask, kp, 15, 255, -1)
        
        elif jewelry_type == 'bracelet':
            for kp in keypoints:
                cv2.rectangle(mask, (kp[0] - 20, kp[1] - 10), (kp[0] + 20, kp[1] + 10), 255, -1)
        
        elif jewelry_type in ['bindi', 'nose_ring']:
            if keypoints:
                cv2.circle(mask, keypoints[0], 15, 255, -1)
        
        return mask
    
    def _create_fallback_mask(self, image: np.ndarray, jewelry_type: str) -> np.ndarray:
        """Create fallback mask when pose detection fails"""
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        
        if jewelry_type == 'necklace':
            center_x, center_y = width // 2, height // 3
            cv2.ellipse(mask, (center_x, center_y), (width // 4, 30), 0, 0, 360, 255, -1)
        elif jewelry_type == 'earring':
            cv2.circle(mask, (width // 4, height // 4), 25, 255, -1)
            cv2.circle(mask, (3 * width // 4, height // 4), 25, 255, -1)
        elif jewelry_type == 'ring':
            cv2.circle(mask, (width // 4, 3 * height // 4), 15, 255, -1)
            cv2.circle(mask, (3 * width // 4, 3 * height // 4), 15, 255, -1)
        elif jewelry_type == 'bracelet':
            cv2.rectangle(mask, (width // 4 - 20, 3 * height // 4 - 10), 
                         (width // 4 + 20, 3 * height // 4 + 10), 255, -1)
            cv2.rectangle(mask, (3 * width // 4 - 20, 3 * height // 4 - 10), 
                         (3 * width // 4 + 20, 3 * height // 4 + 10), 255, -1)
        elif jewelry_type == 'bindi':
            cv2.circle(mask, (width // 2, height // 4), 15, 255, -1)
        elif jewelry_type == 'nose_ring':
            cv2.circle(mask, (width // 2, height // 2), 10, 255, -1)
        
        return mask
    
    def _extract_image_features(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Extract enhanced features from image region using U-Net-like processing
        Simulates U-Net encoder features for better mask refinement
        """
        try:
            # Apply mask to image
            masked_image = cv2.bitwise_and(image, image, mask=mask)
            
            # Multi-scale feature extraction (simulating U-Net encoder)
            features = []
            
            # Scale 1: Original resolution features
            features.extend(self._extract_scale_features(masked_image, mask, scale=1.0))
            
            # Scale 2: Half resolution features
            h, w = masked_image.shape[:2]
            small_image = cv2.resize(masked_image, (w//2, h//2))
            small_mask = cv2.resize(mask, (w//2, h//2))
            features.extend(self._extract_scale_features(small_image, small_mask, scale=0.5))
            
            # Scale 3: Quarter resolution features
            tiny_image = cv2.resize(masked_image, (w//4, h//4))
            tiny_mask = cv2.resize(mask, (w//4, h//4))
            features.extend(self._extract_scale_features(tiny_image, tiny_mask, scale=0.25))
            
            # Combine all features
            combined_features = np.concatenate(features)
            
            # Pad to fixed size for MLP compatibility
            if len(combined_features) < 256:
                combined_features = np.pad(combined_features, (0, 256 - len(combined_features)))
            else:
                combined_features = combined_features[:256]
            
            return combined_features
            
        except Exception as e:
            logger.error(f"Error extracting enhanced image features: {e}")
            return np.zeros(256)
    
    def _extract_scale_features(self, image: np.ndarray, mask: np.ndarray, scale: float) -> List[np.ndarray]:
        """
        Extract features at a specific scale
        Simulates U-Net encoder block processing
        """
        try:
            features = []
            
            # Convert to different color spaces
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
            # 1. Histogram features (color distribution)
            hist_b = cv2.calcHist([image], [0], mask, [32], [0, 256])
            hist_g = cv2.calcHist([image], [1], mask, [32], [0, 256])
            hist_r = cv2.calcHist([image], [2], mask, [32], [0, 256])
            hist_features = np.concatenate([hist_b.flatten(), hist_g.flatten(), hist_r.flatten()])
            hist_features = hist_features / (np.sum(hist_features) + 1e-8)  # Normalize
            features.append(hist_features)
            
            # 2. Texture features (simulating convolutional filters)
            # Gabor-like texture analysis
            texture_features = self._extract_texture_features(gray, mask)
            features.append(texture_features)
            
            # 3. Edge features (simulating edge detection layers)
            edge_features = self._extract_edge_features(gray, mask)
            features.append(edge_features)
            
            # 4. Statistical features (simulating pooling layers)
            stat_features = self._extract_statistical_features(image, mask)
            features.append(stat_features)
            
            # 5. Scale-aware features
            scale_features = np.array([scale, np.sum(mask > 0) / (mask.shape[0] * mask.shape[1])])
            features.append(scale_features)
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting scale features: {e}")
            return [np.zeros(32), np.zeros(16), np.zeros(8), np.zeros(4), np.zeros(2)]
    
    def _extract_texture_features(self, gray_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Extract texture features using Gabor-like filters"""
        try:
            # Apply different kernel sizes (simulating different filter scales)
            kernels = [
                np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]),  # Horizontal
                np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),  # Vertical
                np.array([[-1, -1, 0], [-1, 0, 1], [0, 1, 1]]),   # Diagonal
                np.array([[0, 1, 1], [-1, 0, 1], [-1, -1, 0]])   # Anti-diagonal
            ]
            
            texture_features = []
            for kernel in kernels:
                filtered = cv2.filter2D(gray_image, cv2.CV_64F, kernel)
                masked_filtered = cv2.bitwise_and(filtered.astype(np.uint8), filtered.astype(np.uint8), mask=mask)
                texture_features.append(np.mean(masked_filtered[mask > 0]))
                texture_features.append(np.std(masked_filtered[mask > 0]))
            
            return np.array(texture_features)
            
        except Exception as e:
            logger.error(f"Error extracting texture features: {e}")
            return np.zeros(8)
    
    def _extract_edge_features(self, gray_image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Extract edge features using multiple edge detection methods"""
        try:
            edge_features = []
            
            # Canny edge detection with different thresholds
            edges1 = cv2.Canny(gray_image, 50, 150)
            edges2 = cv2.Canny(gray_image, 100, 200)
            
            # Apply mask and calculate edge density
            masked_edges1 = cv2.bitwise_and(edges1, edges1, mask=mask)
            masked_edges2 = cv2.bitwise_and(edges2, edges2, mask=mask)
            
            edge_features.append(np.sum(masked_edges1 > 0) / (np.sum(mask > 0) + 1e-8))
            edge_features.append(np.sum(masked_edges2 > 0) / (np.sum(mask > 0) + 1e-8))
            
            # Laplacian edge detection
            laplacian = cv2.Laplacian(gray_image, cv2.CV_64F)
            masked_laplacian = cv2.bitwise_and(laplacian.astype(np.uint8), laplacian.astype(np.uint8), mask=mask)
            edge_features.append(np.mean(np.absolute(masked_laplacian[mask > 0])))
            
            return np.array(edge_features)
            
        except Exception as e:
            logger.error(f"Error extracting edge features: {e}")
            return np.zeros(3)
    
    def _extract_statistical_features(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Extract statistical features (simulating pooling operations)"""
        try:
            # Apply mask to each channel
            masked_image = cv2.bitwise_and(image, image, mask=mask)
            
            # Calculate statistics for each channel
            stat_features = []
            for channel in range(3):
                channel_data = masked_image[:, :, channel][mask > 0]
                if len(channel_data) > 0:
                    stat_features.extend([
                        np.mean(channel_data),
                        np.std(channel_data),
                        np.median(channel_data),
                        np.percentile(channel_data, 25),
                        np.percentile(channel_data, 75)
                    ])
                else:
                    stat_features.extend([0, 0, 0, 0, 0])
            
            return np.array(stat_features)
            
        except Exception as e:
            logger.error(f"Error extracting statistical features: {e}")
            return np.zeros(15)
    
    def _smooth_mask(self, mask: np.ndarray) -> np.ndarray:
        """Apply smoothing operations to mask"""
        try:
            # Apply morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Apply Gaussian blur
            mask = cv2.GaussianBlur(mask, (3, 3), 0)
            
            # Threshold to ensure binary mask
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
            return mask
            
        except Exception as e:
            logger.error(f"Error smoothing mask: {e}")
            return mask
    
    def process_enhanced_masking(self, model_image: np.ndarray, 
                                ornament_image: np.ndarray,
                                jewelry_type: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Complete enhanced masking pipeline implementing paper's techniques
        
        Args:
            model_image: Model/person image
            ornament_image: Ornament image
            jewelry_type: Type of jewelry
            
        Returns:
            Tuple of (refined_mask, reference_mask, processing_info)
        """
        try:
            logger.info(f"Starting enhanced masking pipeline for {jewelry_type}")
            
            processing_info = {
                'jewelry_type': jewelry_type,
                'reference_mask_extracted': False,
                'coarse_mask_generated': False,
                'iterative_refinement_applied': False,
                'attention_guidance_applied': False
            }
            
            # Step 1: Extract reference ornament mask (M_o)
            logger.info("Step 1: Extracting reference ornament mask...")
            reference_mask = self.extract_reference_ornament_mask(ornament_image, jewelry_type)
            if reference_mask is not None:
                processing_info['reference_mask_extracted'] = True
            
            # Step 2: Generate coarse bounding mask (M_b)
            logger.info("Step 2: Generating coarse bounding mask...")
            coarse_mask = self.generate_coarse_bounding_mask(model_image, jewelry_type)
            if coarse_mask is not None:
                processing_info['coarse_mask_generated'] = True
            
            # Step 3: Iterative mask refinement (M_p^T)
            logger.info("Step 3: Applying iterative mask refinement...")
            refined_mask = self.iterative_mask_refinement(
                model_image, ornament_image, coarse_mask, reference_mask, jewelry_type
            )
            processing_info['iterative_refinement_applied'] = True
            
            # Step 4: Apply attention guidance
            logger.info("Step 4: Applying attention guidance...")
            attention_guided_mask = self.apply_attention_guidance(
                model_image, reference_mask, jewelry_type
            )
            processing_info['attention_guidance_applied'] = True
            
            # Combine refined mask with attention guidance
            final_mask = cv2.bitwise_and(refined_mask, attention_guided_mask)
            
            logger.info("Enhanced masking pipeline completed successfully")
            return final_mask, reference_mask, processing_info
            
        except Exception as e:
            logger.error(f"Error in enhanced masking pipeline: {e}")
            processing_info['error'] = str(e)
            return None, None, processing_info
    
    def _apply_soft_edges(self, mask: np.ndarray, feather_radius: int = 15) -> np.ndarray:
        """Apply soft edge feathering to mask for natural integration"""
        try:
            # Create Gaussian blur for soft edges
            kernel_size = feather_radius * 2 + 1
            blurred_mask = cv2.GaussianBlur(mask, (kernel_size, kernel_size), feather_radius / 3)
            
            # Apply morphological operations for smoother transitions
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (feather_radius, feather_radius))
            smoothed_mask = cv2.morphologyEx(blurred_mask, cv2.MORPH_CLOSE, kernel)
            
            # Ensure proper value range
            soft_mask = cv2.normalize(smoothed_mask, None, 0, 255, cv2.NORM_MINMAX)
            
            return soft_mask.astype(np.uint8)
            
        except Exception as e:
            logger.error(f"Error applying soft edges: {e}")
            return mask
    
    def extract_paper_features(self, model_image: np.ndarray, ornament_image: np.ndarray,
                              jewelry_type: str) -> Dict:
        """
        Extract features using paper's approach (CLIP + ReferenceNet)
        
        Args:
            model_image: Model image
            ornament_image: Ornament image
            jewelry_type: Type of jewelry
            
        Returns:
            Dictionary containing extracted features
        """
        try:
            logger.info("Extracting features using paper's approach")
            
            features = {}
            
            # Step 1: Extract reference ornament mask
            reference_mask = self.extract_reference_ornament_mask(ornament_image, jewelry_type)
            if reference_mask is None:
                logger.warning("Failed to extract reference mask")
                return features
            
            # Step 2: Extract CLIP semantic guidance
            semantic_guidance = self.clip_extractor.create_semantic_guidance(
                ornament_image, jewelry_type
            )
            if semantic_guidance is not None:
                features['semantic_guidance'] = semantic_guidance
                logger.info("CLIP semantic guidance extracted")
            
            # Step 3: Extract ReferenceNet features
            ornament_features = self.referencenet.extract_ornament_features(
                ornament_image, reference_mask
            )
            if ornament_features is not None:
                features['ornament_features'] = ornament_features
                logger.info("ReferenceNet ornament features extracted")
            
            # Step 4: Extract model features
            coarse_mask = self.generate_coarse_bounding_mask(model_image, jewelry_type)
            if coarse_mask is not None:
                model_features = self.referencenet.extract_model_features(
                    model_image, coarse_mask
                )
                if model_features is not None:
                    features['model_features'] = model_features
                    logger.info("ReferenceNet model features extracted")
            
            # Step 5: Combine features for attention guidance
            if 'ornament_features' in features and 'model_features' in features:
                combined_features = self.referencenet.combine_features(
                    features['ornament_features'], features['model_features']
                )
                if combined_features is not None:
                    features['combined_features'] = combined_features
                    logger.info("Combined features for attention guidance")
            
            logger.info(f"Paper features extracted: {list(features.keys())}")
            return features
            
        except Exception as e:
            logger.error(f"Error extracting paper features: {e}")
            return {}
    
    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'pose'):
            self.pose.close()
        if hasattr(self, 'sam'):
            del self.sam
        if hasattr(self, 'clip_extractor'):
            self.clip_extractor.cleanup()
        if hasattr(self, 'referencenet'):
            self.referencenet.cleanup()
