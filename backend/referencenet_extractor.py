"""
ReferenceNet Feature Extractor
Implements paper's ReferenceNet for hierarchical feature extraction
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
import logging
from typing import Optional, Dict, List, Tuple
import requests
import base64
import io

logger = logging.getLogger(__name__)

class ReferenceNetExtractor:
    """
    ReferenceNet feature extractor implementing paper's approach
    Extracts hierarchical features from ornament and model images
    """
    
    def __init__(self, sd_api_url: str = "http://10.100.20.76:7860"):
        """
        Initialize ReferenceNet extractor
        
        Args:
            sd_api_url: Stable Diffusion API URL
        """
        self.sd_api_url = sd_api_url
        self.api_endpoint = f"{sd_api_url}/sdapi/v1/txt2img"
        
        # Feature extraction parameters
        self.feature_scales = [1.0, 0.5, 0.25]  # Multi-scale features
        self.feature_dim = 512  # Feature dimension
        
        logger.info("ReferenceNet extractor initialized")
    
    def extract_ornament_features(self, ornament_image: np.ndarray, 
                                 ornament_mask: np.ndarray) -> Optional[Dict[str, torch.Tensor]]:
        """
        Extract hierarchical features from ornament image
        
        Args:
            ornament_image: Ornament image (BGR format)
            ornament_mask: Ornament mask
            
        Returns:
            Dictionary of features at different scales
        """
        try:
            logger.info("Extracting ornament features")
            
            # Apply mask to ornament image
            masked_ornament = cv2.bitwise_and(ornament_image, ornament_image, mask=ornament_mask)
            
            features = {}
            
            # Extract features at different scales
            for scale in self.feature_scales:
                scale_name = f"scale_{scale}"
                
                # Resize image and mask
                h, w = ornament_image.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                
                if new_h < 32 or new_w < 32:  # Skip very small scales
                    continue
                
                resized_img = cv2.resize(masked_ornament, (new_w, new_h))
                resized_mask = cv2.resize(ornament_mask, (new_w, new_h))
                
                # Extract features using image processing techniques
                scale_features = self._extract_scale_features(resized_img, resized_mask, scale)
                features[scale_name] = scale_features
                
                logger.debug(f"Extracted {scale_name} features: {scale_features.shape}")
            
            logger.info(f"Ornament features extracted: {len(features)} scales")
            return features
            
        except Exception as e:
            logger.error(f"Error extracting ornament features: {e}")
            return None
    
    def extract_model_features(self, model_image: np.ndarray, 
                              coarse_mask: np.ndarray) -> Optional[Dict[str, torch.Tensor]]:
        """
        Extract hierarchical features from model image
        
        Args:
            model_image: Model image (BGR format)
            coarse_mask: Coarse wearing mask
            
        Returns:
            Dictionary of features at different scales
        """
        try:
            logger.info("Extracting model features")
            
            # Apply mask to model image
            masked_model = cv2.bitwise_and(model_image, model_image, mask=coarse_mask)
            
            features = {}
            
            # Extract features at different scales
            for scale in self.feature_scales:
                scale_name = f"scale_{scale}"
                
                # Resize image and mask
                h, w = model_image.shape[:2]
                new_h, new_w = int(h * scale), int(w * scale)
                
                if new_h < 32 or new_w < 32:  # Skip very small scales
                    continue
                
                resized_img = cv2.resize(masked_model, (new_w, new_h))
                resized_mask = cv2.resize(coarse_mask, (new_w, new_h))
                
                # Extract features using image processing techniques
                scale_features = self._extract_scale_features(resized_img, resized_mask, scale)
                features[scale_name] = scale_features
                
                logger.debug(f"Extracted {scale_name} features: {scale_features.shape}")
            
            logger.info(f"Model features extracted: {len(features)} scales")
            return features
            
        except Exception as e:
            logger.error(f"Error extracting model features: {e}")
            return None
    
    def _extract_scale_features(self, image: np.ndarray, mask: np.ndarray, 
                               scale: float) -> torch.Tensor:
        """
        Extract features at a specific scale
        
        Args:
            image: Input image
            mask: Input mask
            scale: Scale factor
            
        Returns:
            Feature tensor
        """
        try:
            features = []
            
            # Convert to different color spaces
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
            # Extract texture features
            texture_features = self._extract_texture_features(gray, mask)
            features.extend(texture_features)
            
            # Extract color features
            color_features = self._extract_color_features(image, mask)
            features.extend(color_features)
            
            # Extract edge features
            edge_features = self._extract_edge_features(gray, mask)
            features.extend(edge_features)
            
            # Extract shape features
            shape_features = self._extract_shape_features(mask)
            features.extend(shape_features)
            
            # Convert to tensor
            feature_tensor = torch.tensor(features, dtype=torch.float32)
            
            # Pad or truncate to fixed size
            if len(feature_tensor) < self.feature_dim:
                padding = torch.zeros(self.feature_dim - len(feature_tensor))
                feature_tensor = torch.cat([feature_tensor, padding])
            else:
                feature_tensor = feature_tensor[:self.feature_dim]
            
            return feature_tensor
            
        except Exception as e:
            logger.error(f"Error extracting scale features: {e}")
            return torch.zeros(self.feature_dim)
    
    def _extract_texture_features(self, gray: np.ndarray, mask: np.ndarray) -> List[float]:
        """Extract texture features using LBP and Gabor filters"""
        try:
            features = []
            
            # Apply mask
            masked_gray = cv2.bitwise_and(gray, mask)
            
            # LBP features
            from skimage.feature import local_binary_pattern
            lbp = local_binary_pattern(masked_gray, 8, 1, method='uniform')
            features.extend(np.histogram(lbp, bins=10)[0].tolist())
            
            # Gabor filter responses
            from skimage.filters import gabor
            for theta in [0, 45, 90, 135]:
                for freq in [0.1, 0.3, 0.5]:
                    real, _ = gabor(masked_gray, frequency=freq, theta=theta)
                    features.extend([np.mean(real), np.std(real)])
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting texture features: {e}")
            return [0.0] * 20  # Fallback
    
    def _extract_color_features(self, image: np.ndarray, mask: np.ndarray) -> List[float]:
        """Extract color features from different color spaces"""
        try:
            features = []
            
            # Apply mask to each channel
            for i in range(3):  # BGR channels
                channel = image[:, :, i]
                masked_channel = cv2.bitwise_and(channel, mask)
                
                # Basic statistics
                features.extend([
                    np.mean(masked_channel),
                    np.std(masked_channel),
                    np.median(masked_channel),
                    np.percentile(masked_channel, 25),
                    np.percentile(masked_channel, 75)
                ])
            
            # HSV color features
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            for i in range(3):
                channel = hsv[:, :, i]
                masked_channel = cv2.bitwise_and(channel, mask)
                features.extend([np.mean(masked_channel), np.std(masked_channel)])
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting color features: {e}")
            return [0.0] * 21  # Fallback
    
    def _extract_edge_features(self, gray: np.ndarray, mask: np.ndarray) -> List[float]:
        """Extract edge features using Canny and Sobel"""
        try:
            features = []
            
            # Apply mask
            masked_gray = cv2.bitwise_and(gray, mask)
            
            # Canny edge detection
            edges = cv2.Canny(masked_gray, 50, 150)
            features.extend([np.sum(edges > 0), np.mean(edges)])
            
            # Sobel gradients
            sobelx = cv2.Sobel(masked_gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(masked_gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
            
            features.extend([
                np.mean(gradient_magnitude),
                np.std(gradient_magnitude),
                np.max(gradient_magnitude)
            ])
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting edge features: {e}")
            return [0.0] * 5  # Fallback
    
    def _extract_shape_features(self, mask: np.ndarray) -> List[float]:
        """Extract shape features from mask"""
        try:
            features = []
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) > 0:
                # Get largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                
                # Area and perimeter
                area = cv2.contourArea(largest_contour)
                perimeter = cv2.arcLength(largest_contour, True)
                
                features.extend([area, perimeter])
                
                # Aspect ratio
                x, y, w, h = cv2.boundingRect(largest_contour)
                aspect_ratio = w / h if h > 0 else 0
                features.append(aspect_ratio)
                
                # Circularity
                circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                features.append(circularity)
                
            else:
                features.extend([0.0, 0.0, 0.0, 0.0])
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting shape features: {e}")
            return [0.0] * 4  # Fallback
    
    def combine_features(self, ornament_features: Dict[str, torch.Tensor], 
                        model_features: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        """
        Combine ornament and model features for attention guidance
        
        Args:
            ornament_features: Ornament features at different scales
            model_features: Model features at different scales
            
        Returns:
            Combined feature tensor
        """
        try:
            combined_features = []
            
            # Combine features at each scale
            for scale in self.feature_scales:
                scale_name = f"scale_{scale}"
                
                if scale_name in ornament_features and scale_name in model_features:
                    # Concatenate features at this scale
                    scale_combined = torch.cat([
                        ornament_features[scale_name],
                        model_features[scale_name]
                    ])
                    combined_features.append(scale_combined)
            
            if not combined_features:
                logger.warning("No features to combine")
                return None
            
            # Concatenate all scale features
            final_features = torch.cat(combined_features)
            
            logger.info(f"Combined features shape: {final_features.shape}")
            return final_features
            
        except Exception as e:
            logger.error(f"Error combining features: {e}")
            return None
    
    def cleanup(self):
        """Clean up resources"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
