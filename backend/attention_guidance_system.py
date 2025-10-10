"""
Advanced Attention Guidance System
Implements paper's multi-scale attention guidance for SD inpainting
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
import logging
from typing import Dict, List, Tuple, Optional
import requests
import base64
import io
from PIL import Image

logger = logging.getLogger(__name__)

class AttentionGuidanceSystem:
    """
    Advanced attention guidance system implementing paper's approach
    Guides SD inpainting using multi-scale attention maps
    """
    
    def __init__(self, sd_api_url: str = "http://10.100.20.76:7860"):
        """
        Initialize attention guidance system
        
        Args:
            sd_api_url: Stable Diffusion API URL
        """
        self.sd_api_url = sd_api_url
        self.api_endpoint = f"{sd_api_url}/sdapi/v1/img2img"
        
        # Attention guidance parameters
        self.attention_scales = [1.0, 0.5, 0.25]
        self.attention_weight = 0.7
        self.guidance_strength = 0.8
        
        logger.info("Attention guidance system initialized")
    
    def create_attention_guidance(self, 
                                 model_image: np.ndarray,
                                 ornament_image: np.ndarray,
                                 reference_mask: np.ndarray,
                                 paper_features: Dict,
                                 jewelry_type: str) -> Dict:
        """
        Create attention guidance for SD inpainting
        
        Args:
            model_image: Model image
            ornament_image: Ornament image
            reference_mask: Reference ornament mask
            paper_features: Extracted paper features
            jewelry_type: Type of jewelry
            
        Returns:
            Dictionary containing attention guidance maps
        """
        try:
            logger.info(f"Creating attention guidance for {jewelry_type}")
            
            guidance_maps = {}
            
            # Extract features for attention guidance
            if 'ornament_features' in paper_features and 'model_features' in paper_features:
                ornament_features = paper_features['ornament_features']
                model_features = paper_features['model_features']
                
                # Create attention maps at different scales
                for scale in self.attention_scales:
                    scale_name = f"scale_{scale}"
                    
                    if scale_name in ornament_features and scale_name in model_features:
                        attention_map = self._create_scale_attention_map(
                            ornament_features[scale_name],
                            model_features[scale_name],
                            model_image.shape[:2],
                            scale
                        )
                        guidance_maps[scale_name] = attention_map
                
                # Create combined attention guidance
                combined_guidance = self._combine_attention_maps(guidance_maps)
                guidance_maps['combined'] = combined_guidance
                
                # Create semantic attention using CLIP features
                if 'semantic_guidance' in paper_features:
                    semantic_attention = self._create_semantic_attention(
                        paper_features['semantic_guidance'],
                        model_image.shape[:2]
                    )
                    guidance_maps['semantic'] = semantic_attention
                
                logger.info(f"Attention guidance created: {list(guidance_maps.keys())}")
                return guidance_maps
            
            else:
                logger.warning("Missing features for attention guidance")
                return self._create_fallback_guidance(model_image, reference_mask)
                
        except Exception as e:
            logger.error(f"Error creating attention guidance: {e}")
            return self._create_fallback_guidance(model_image, reference_mask)
    
    def _create_scale_attention_map(self, 
                                   ornament_features: torch.Tensor,
                                   model_features: torch.Tensor,
                                   target_shape: Tuple[int, int],
                                   scale: float) -> np.ndarray:
        """
        Create attention map at specific scale
        
        Args:
            ornament_features: Ornament features at this scale
            model_features: Model features at this scale
            target_shape: Target output shape (height, width)
            scale: Scale factor
            
        Returns:
            Attention map as numpy array
        """
        try:
            # Convert to numpy if needed
            if isinstance(ornament_features, torch.Tensor):
                ornament_features = ornament_features.cpu().numpy()
            if isinstance(model_features, torch.Tensor):
                model_features = model_features.cpu().numpy()
            
            # Calculate feature similarity
            similarity = self._calculate_feature_similarity(ornament_features, model_features)
            
            # Create attention map
            attention_map = self._similarity_to_attention_map(similarity, target_shape, scale)
            
            return attention_map
            
        except Exception as e:
            logger.error(f"Error creating scale attention map: {e}")
            return np.ones(target_shape, dtype=np.float32) * 0.5
    
    def _calculate_feature_similarity(self, 
                                    ornament_features: np.ndarray,
                                    model_features: np.ndarray) -> float:
        """Calculate similarity between ornament and model features"""
        try:
            # Normalize features
            ornament_norm = ornament_features / (np.linalg.norm(ornament_features) + 1e-8)
            model_norm = model_features / (np.linalg.norm(model_features) + 1e-8)
            
            # Calculate cosine similarity
            similarity = np.dot(ornament_norm, model_norm)
            
            # Apply sigmoid activation
            similarity = 1 / (1 + np.exp(-similarity * 5.0))
            
            return similarity
            
        except Exception as e:
            logger.error(f"Error calculating feature similarity: {e}")
            return 0.5
    
    def _similarity_to_attention_map(self, 
                                   similarity: float,
                                   target_shape: Tuple[int, int],
                                   scale: float) -> np.ndarray:
        """Convert similarity score to attention map"""
        try:
            h, w = target_shape
            
            # Create base attention map
            attention_map = np.full((h, w), similarity, dtype=np.float32)
            
            # Apply scale-based modulation
            if scale < 1.0:
                # Downscale attention for smaller scales
                attention_map = cv2.resize(attention_map, (int(w * scale), int(h * scale)))
                attention_map = cv2.resize(attention_map, (w, h))
            
            # Apply Gaussian blur for smooth attention
            kernel_size = max(3, int(5 * scale))
            if kernel_size % 2 == 0:
                kernel_size += 1
            attention_map = cv2.GaussianBlur(attention_map, (kernel_size, kernel_size), 0)
            
            return attention_map
            
        except Exception as e:
            logger.error(f"Error converting similarity to attention map: {e}")
            return np.full(target_shape, 0.5, dtype=np.float32)
    
    def _combine_attention_maps(self, guidance_maps: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine attention maps from different scales"""
        try:
            if not guidance_maps:
                return np.ones((512, 512), dtype=np.float32) * 0.5
            
            # Get target shape from first map
            target_shape = list(guidance_maps.values())[0].shape
            
            # Resize all maps to same shape
            resized_maps = []
            for map_name, attention_map in guidance_maps.items():
                if map_name != 'combined' and map_name != 'semantic':
                    resized_map = cv2.resize(attention_map, (target_shape[1], target_shape[0]))
                    resized_maps.append(resized_map)
            
            if not resized_maps:
                return np.ones(target_shape, dtype=np.float32) * 0.5
            
            # Weighted combination
            weights = [1.0, 0.7, 0.5]  # Higher weight for larger scales
            combined_map = np.zeros(target_shape, dtype=np.float32)
            total_weight = 0.0
            
            for i, attention_map in enumerate(resized_maps):
                weight = weights[i] if i < len(weights) else 0.3
                combined_map += attention_map * weight
                total_weight += weight
            
            if total_weight > 0:
                combined_map /= total_weight
            
            # Normalize to [0, 1]
            combined_map = np.clip(combined_map, 0, 1)
            
            return combined_map
            
        except Exception as e:
            logger.error(f"Error combining attention maps: {e}")
            return np.ones((512, 512), dtype=np.float32) * 0.5
    
    def _create_semantic_attention(self, 
                                 semantic_guidance: torch.Tensor,
                                 target_shape: Tuple[int, int]) -> np.ndarray:
        """Create semantic attention using CLIP features"""
        try:
            # Convert semantic guidance to attention map
            if isinstance(semantic_guidance, torch.Tensor):
                semantic_features = semantic_guidance.cpu().numpy()
            else:
                semantic_features = semantic_guidance
            
            # Create attention map based on semantic features
            h, w = target_shape
            
            # Use first few dimensions of semantic features
            if len(semantic_features.shape) > 1:
                semantic_vector = semantic_features[0]  # Take first sample
            else:
                semantic_vector = semantic_features
            
            # Create attention map
            attention_map = np.full((h, w), 0.5, dtype=np.float32)
            
            # Apply semantic guidance
            if len(semantic_vector) > 0:
                # Use mean of semantic features as attention strength
                attention_strength = np.mean(semantic_vector[:min(100, len(semantic_vector))])
                attention_strength = 1 / (1 + np.exp(-attention_strength * 2.0))  # Sigmoid
                
                # Create gradient attention map
                y, x = np.ogrid[:h, :w]
                center_y, center_x = h // 2, w // 2
                
                # Create radial gradient
                distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                max_distance = np.sqrt(center_x**2 + center_y**2)
                
                # Apply attention strength
                attention_map = attention_strength * (1 - distance / max_distance)
                attention_map = np.clip(attention_map, 0, 1)
            
            return attention_map
            
        except Exception as e:
            logger.error(f"Error creating semantic attention: {e}")
            return np.ones(target_shape, dtype=np.float32) * 0.5
    
    def _create_fallback_guidance(self, 
                                model_image: np.ndarray,
                                reference_mask: np.ndarray) -> Dict:
        """Create fallback attention guidance"""
        try:
            h, w = model_image.shape[:2]
            
            # Create simple attention map based on reference mask
            attention_map = reference_mask.astype(np.float32) / 255.0
            
            # Apply Gaussian blur
            attention_map = cv2.GaussianBlur(attention_map, (15, 15), 0)
            
            return {
                'combined': attention_map,
                'fallback': True
            }
            
        except Exception as e:
            logger.error(f"Error creating fallback guidance: {e}")
            return {
                'combined': np.ones((512, 512), dtype=np.float32) * 0.5,
                'fallback': True
            }
    
    def enhance_inpainting_prompt(self, 
                                base_prompt: str,
                                attention_guidance: Dict,
                                jewelry_type: str) -> str:
        """
        Enhance inpainting prompt using attention guidance
        
        Args:
            base_prompt: Base inpainting prompt
            attention_guidance: Attention guidance maps
            jewelry_type: Type of jewelry
            
        Returns:
            Enhanced prompt
        """
        try:
            # Analyze attention guidance
            if 'combined' in attention_guidance:
                attention_map = attention_guidance['combined']
                attention_strength = np.mean(attention_map)
                
                # Add attention-based modifiers
                if attention_strength > 0.7:
                    attention_modifier = "high attention, detailed focus, precise placement"
                elif attention_strength > 0.5:
                    attention_modifier = "moderate attention, balanced detail"
                else:
                    attention_modifier = "subtle attention, soft integration"
            else:
                attention_modifier = "balanced attention, natural integration"
            
            # Create enhanced prompt
            enhanced_prompt = f"{base_prompt}, {attention_modifier}, attention-guided inpainting, multi-scale features"
            
            # Add jewelry-specific attention cues
            jewelry_attention_cues = {
                'necklace': "neck area focus, collar bone alignment, natural drape",
                'earring': "ear lobe positioning, ear anatomy alignment",
                'ring': "finger positioning, knuckle alignment, natural fit",
                'bracelet': "wrist positioning, arm alignment, natural curve"
            }
            
            if jewelry_type in jewelry_attention_cues:
                enhanced_prompt += f", {jewelry_attention_cues[jewelry_type]}"
            
            logger.info(f"Enhanced prompt created: {len(enhanced_prompt)} characters")
            return enhanced_prompt
            
        except Exception as e:
            logger.error(f"Error enhancing inpainting prompt: {e}")
            return base_prompt
    
    def cleanup(self):
        """Clean up resources"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
