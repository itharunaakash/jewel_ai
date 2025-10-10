"""
Iterative Mask Refinement System
Implements paper's iterative mask refinement over diffusion timesteps
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
import logging
from typing import Dict, List, Tuple, Optional
from enhanced_masking_system import EnhancedMaskingSystem

logger = logging.getLogger(__name__)

class IterativeMaskRefiner:
    """
    Implements paper's iterative mask refinement process
    Refines masks over diffusion timesteps using MLP and attention guidance
    """
    
    def __init__(self, masking_system: EnhancedMaskingSystem):
        """
        Initialize iterative mask refiner
        
        Args:
            masking_system: Enhanced masking system instance
        """
        self.masking_system = masking_system
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Refinement parameters
        self.num_timesteps = 20
        self.refinement_strength = 0.8
        self.attention_weight = 0.6
        
        logger.info("Iterative mask refiner initialized")
    
    def refine_mask_iteratively(self, 
                               model_image: np.ndarray,
                               ornament_image: np.ndarray,
                               coarse_mask: np.ndarray,
                               reference_mask: np.ndarray,
                               jewelry_type: str,
                               paper_features: Dict) -> Tuple[np.ndarray, Dict]:
        """
        Perform iterative mask refinement over diffusion timesteps
        
        Args:
            model_image: Model image
            ornament_image: Ornament image
            coarse_mask: Initial coarse mask
            reference_mask: Reference ornament mask
            jewelry_type: Type of jewelry
            paper_features: Extracted paper features
            
        Returns:
            Tuple of (refined_mask, refinement_info)
        """
        try:
            logger.info(f"Starting iterative mask refinement for {jewelry_type}")
            
            # Initialize refinement tracking
            refinement_info = {
                'timesteps': [],
                'mask_changes': [],
                'attention_weights': [],
                'refinement_scores': []
            }
            
            # Start with coarse mask
            current_mask = coarse_mask.copy()
            
            # Extract features for refinement
            if 'ornament_features' not in paper_features or 'model_features' not in paper_features:
                logger.warning("Missing features for refinement, using basic approach")
                return self._basic_mask_refinement(current_mask, reference_mask)
            
            ornament_features = paper_features['ornament_features']
            model_features = paper_features['model_features']
            
            # Iterative refinement over timesteps
            for timestep in range(self.num_timesteps):
                logger.debug(f"Refining mask at timestep {timestep + 1}/{self.num_timesteps}")
                
                # Calculate refinement step
                alpha = self._calculate_alpha(timestep)
                
                # Apply attention guidance
                attention_guidance = self._apply_attention_guidance(
                    current_mask, reference_mask, ornament_features, model_features
                )
                
                # Refine mask using MLP
                refined_mask = self._refine_mask_with_mlp(
                    current_mask, ornament_features, model_features, alpha
                )
                
                # Apply attention guidance
                refined_mask = self._blend_with_attention(
                    refined_mask, attention_guidance, alpha
                )
                
                # Calculate mask change
                mask_change = self._calculate_mask_change(current_mask, refined_mask)
                
                # Update current mask
                current_mask = refined_mask
                
                # Track refinement progress
                refinement_info['timesteps'].append(timestep + 1)
                refinement_info['mask_changes'].append(mask_change)
                refinement_info['attention_weights'].append(alpha)
                refinement_info['refinement_scores'].append(self._calculate_refinement_score(refined_mask))
                
                # Early stopping if convergence
                if mask_change < 0.01:  # 1% change threshold
                    logger.info(f"Mask refinement converged at timestep {timestep + 1}")
                    break
            
            # Final post-processing
            final_mask = self._post_process_mask(current_mask, reference_mask)
            
            logger.info(f"Iterative mask refinement completed: {len(refinement_info['timesteps'])} timesteps")
            return final_mask, refinement_info
            
        except Exception as e:
            logger.error(f"Error in iterative mask refinement: {e}")
            return self._basic_mask_refinement(coarse_mask, reference_mask)
    
    def _calculate_alpha(self, timestep: int) -> float:
        """Calculate alpha value for current timestep"""
        # Linear decay from 1.0 to 0.1
        return max(0.1, 1.0 - (timestep / self.num_timesteps) * 0.9)
    
    def _apply_attention_guidance(self, 
                                 current_mask: np.ndarray,
                                 reference_mask: np.ndarray,
                                 ornament_features: Dict,
                                 model_features: Dict) -> np.ndarray:
        """
        Apply attention guidance using paper's approach
        
        Args:
            current_mask: Current mask state
            reference_mask: Reference ornament mask
            ornament_features: Ornament features at different scales
            model_features: Model features at different scales
            
        Returns:
            Attention guidance mask
        """
        try:
            # Create attention guidance at different scales
            attention_maps = []
            
            for scale in [1.0, 0.5, 0.25]:
                scale_name = f"scale_{scale}"
                
                if scale_name in ornament_features and scale_name in model_features:
                    # Extract features at this scale
                    ornament_feat = ornament_features[scale_name]
                    model_feat = model_features[scale_name]
                    
                    # Calculate attention weights
                    attention_weights = self._calculate_attention_weights(
                        ornament_feat, model_feat
                    )
                    
                    # Resize to match current mask
                    h, w = current_mask.shape
                    attention_map = self._resize_attention_map(
                        attention_weights, h, w
                    )
                    
                    attention_maps.append(attention_map)
            
            if not attention_maps:
                return current_mask
            
            # Combine attention maps
            combined_attention = np.mean(attention_maps, axis=0)
            
            # Apply reference mask constraint
            attention_guidance = combined_attention * (reference_mask / 255.0)
            
            # Normalize
            attention_guidance = cv2.normalize(
                attention_guidance, None, 0, 255, cv2.NORM_MINMAX
            ).astype(np.uint8)
            
            return attention_guidance
            
        except Exception as e:
            logger.error(f"Error applying attention guidance: {e}")
            return current_mask
    
    def _calculate_attention_weights(self, 
                                   ornament_features: torch.Tensor,
                                   model_features: torch.Tensor) -> np.ndarray:
        """Calculate attention weights between ornament and model features"""
        try:
            # Convert to numpy if needed
            if isinstance(ornament_features, torch.Tensor):
                ornament_features = ornament_features.cpu().numpy()
            if isinstance(model_features, torch.Tensor):
                model_features = model_features.cpu().numpy()
            
            # Calculate cosine similarity
            dot_product = np.dot(ornament_features, model_features)
            norm_ornament = np.linalg.norm(ornament_features)
            norm_model = np.linalg.norm(model_features)
            
            if norm_ornament > 0 and norm_model > 0:
                similarity = dot_product / (norm_ornament * norm_model)
            else:
                similarity = 0.0
            
            # Convert to attention weights
            attention_weights = np.exp(similarity * 5.0)  # Scale for better contrast
            attention_weights = attention_weights / (1.0 + attention_weights)  # Sigmoid
            
            return attention_weights
            
        except Exception as e:
            logger.error(f"Error calculating attention weights: {e}")
            return np.array([0.5])  # Neutral weight
    
    def _resize_attention_map(self, attention_weights: np.ndarray, 
                            target_h: int, target_w: int) -> np.ndarray:
        """Resize attention weights to target dimensions"""
        try:
            # Create a simple attention map from weights
            if len(attention_weights.shape) == 0:  # Scalar
                attention_map = np.full((target_h, target_w), attention_weights)
            else:
                # Reshape and resize
                attention_map = attention_weights.reshape(1, -1)
                attention_map = cv2.resize(attention_map, (target_w, target_h))
            
            return attention_map
            
        except Exception as e:
            logger.error(f"Error resizing attention map: {e}")
            return np.full((target_h, target_w), 0.5)
    
    def _refine_mask_with_mlp(self, 
                             current_mask: np.ndarray,
                             ornament_features: Dict,
                             model_features: Dict,
                             alpha: float) -> np.ndarray:
        """Refine mask using MLP"""
        try:
            # Use the existing MLP from masking system
            if hasattr(self.masking_system, 'mask_mlp'):
                # Convert features to tensors
                ornament_tensor = self._features_to_tensor(ornament_features)
                model_tensor = self._features_to_tensor(model_features)
                mask_tensor = torch.tensor(current_mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                
                # Predict refinement
                with torch.no_grad():
                    refinement = self.masking_system.mask_mlp(
                        model_tensor, ornament_tensor, mask_tensor
                    )
                
                # Apply refinement
                refined_mask = current_mask * (1 - alpha) + refinement.squeeze().numpy() * alpha * 255
                refined_mask = np.clip(refined_mask, 0, 255).astype(np.uint8)
                
                return refined_mask
            else:
                # Fallback to basic refinement
                return self._basic_mask_refinement(current_mask, current_mask)
                
        except Exception as e:
            logger.error(f"Error refining mask with MLP: {e}")
            return current_mask
    
    def _features_to_tensor(self, features: Dict) -> torch.Tensor:
        """Convert features dictionary to tensor"""
        try:
            # Combine features from all scales
            combined_features = []
            for scale in [1.0, 0.5, 0.25]:
                scale_name = f"scale_{scale}"
                if scale_name in features:
                    combined_features.append(features[scale_name])
            
            if combined_features:
                return torch.cat(combined_features).unsqueeze(0)
            else:
                return torch.zeros(1, 512)
                
        except Exception as e:
            logger.error(f"Error converting features to tensor: {e}")
            return torch.zeros(1, 512)
    
    def _blend_with_attention(self, 
                             refined_mask: np.ndarray,
                             attention_guidance: np.ndarray,
                             alpha: float) -> np.ndarray:
        """Blend refined mask with attention guidance"""
        try:
            # Blend masks using attention weights
            blended_mask = refined_mask * (1 - self.attention_weight) + \
                          attention_guidance * self.attention_weight
            
            # Apply alpha weighting
            final_mask = refined_mask * (1 - alpha) + blended_mask * alpha
            
            return np.clip(final_mask, 0, 255).astype(np.uint8)
            
        except Exception as e:
            logger.error(f"Error blending with attention: {e}")
            return refined_mask
    
    def _calculate_mask_change(self, old_mask: np.ndarray, new_mask: np.ndarray) -> float:
        """Calculate percentage change between masks"""
        try:
            diff = np.abs(new_mask.astype(float) - old_mask.astype(float))
            total_pixels = old_mask.size
            changed_pixels = np.sum(diff > 10)  # Threshold for significant change
            
            return changed_pixels / total_pixels
            
        except Exception as e:
            logger.error(f"Error calculating mask change: {e}")
            return 0.0
    
    def _calculate_refinement_score(self, mask: np.ndarray) -> float:
        """Calculate refinement quality score"""
        try:
            # Calculate edge sharpness
            edges = cv2.Canny(mask, 50, 150)
            edge_score = np.sum(edges > 0) / mask.size
            
            # Calculate mask coverage
            coverage_score = np.sum(mask > 0) / mask.size
            
            # Combined score
            refinement_score = (edge_score + coverage_score) / 2.0
            
            return refinement_score
            
        except Exception as e:
            logger.error(f"Error calculating refinement score: {e}")
            return 0.5
    
    def _post_process_mask(self, mask: np.ndarray, reference_mask: np.ndarray) -> np.ndarray:
        """Post-process refined mask"""
        try:
            # Apply morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Apply Gaussian blur for smooth edges
            mask = cv2.GaussianBlur(mask, (3, 3), 0)
            
            # Ensure proper value range
            mask = cv2.normalize(mask, None, 0, 255, cv2.NORM_MINMAX)
            
            return mask.astype(np.uint8)
            
        except Exception as e:
            logger.error(f"Error post-processing mask: {e}")
            return mask
    
    def _basic_mask_refinement(self, mask: np.ndarray, reference_mask: np.ndarray) -> np.ndarray:
        """Basic mask refinement fallback"""
        try:
            # Simple blending with reference mask
            refined_mask = mask * 0.7 + reference_mask * 0.3
            
            # Apply soft edges
            refined_mask = cv2.GaussianBlur(refined_mask, (5, 5), 0)
            
            return np.clip(refined_mask, 0, 255).astype(np.uint8)
            
        except Exception as e:
            logger.error(f"Error in basic mask refinement: {e}")
            return mask
