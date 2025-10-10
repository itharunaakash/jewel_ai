"""
Enhanced Jewelry Try-On System
Integrates pose detection, SAM, and advanced inpainting for better results
"""

import cv2
import numpy as np
import os
import json
import time
from typing import Dict, List, Tuple, Optional
import logging

from jewelry_tryon_system import JewelryTryOnSystem
from enhanced_inpainting_processor import EnhancedInpaintingProcessor
from jewelry_result_processor import JewelryResultProcessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedJewelryTryOnSystem(JewelryTryOnSystem):
    """
    Enhanced jewelry try-on system with pose control and advanced inpainting
    """
    
    def __init__(self, 
                 use_enhanced_processing: bool = True,
                 use_controlnet: bool = True,
                 use_sam: bool = True,
                 sd_api_url: str = "http://10.100.20.76:7860"):
        """
        Initialize the enhanced jewelry try-on system
        
        Args:
            use_enhanced_processing: Whether to use enhanced processing
            use_controlnet: Whether to use ControlNet for pose control
            use_sam: Whether to use SAM for mask generation
            sd_api_url: Stable Diffusion API URL
        """
        # Initialize base system
        super().__init__()
        
        self.use_enhanced_processing = use_enhanced_processing
        self.sd_api_url = sd_api_url
        
        # Initialize enhanced processor
        if use_enhanced_processing:
            try:
                self.enhanced_processor = EnhancedInpaintingProcessor(
                    sd_api_url=sd_api_url,
                    use_controlnet=use_controlnet,
                    use_sam=use_sam
                )
                logger.info("Enhanced processing initialized successfully")
            except Exception as e:
                logger.warning(f"Enhanced processing initialization failed: {e}")
                self.use_enhanced_processing = False
                self.enhanced_processor = None
        else:
            self.enhanced_processor = None
        
        # Initialize basic processor as fallback
        self.basic_processor = JewelryResultProcessor(use_sd=False)
    
    def process_image_with_enhanced_inpainting(self,
                                             user_image_path: str,
                                             jewelry_image_path: str,
                                             jewelry_type: str,
                                             output_path: str,
                                             custom_prompt: str = None,
                                             enhancement_strength: float = 0.7,
                                             size_multiplier: float = 1.0) -> Tuple[Optional[np.ndarray], Dict]:
        """
        Process jewelry try-on with enhanced inpainting and pose control
        
        Args:
            user_image_path: Path to user's image
            jewelry_image_path: Path to jewelry image
            jewelry_type: Type of jewelry
            output_path: Output path for result
            custom_prompt: Custom prompt for inpainting
            enhancement_strength: Strength of enhancement (0.0-1.0)
            size_multiplier: Size multiplier for jewelry
            
        Returns:
            Tuple of (result_image, processing_info)
        """
        try:
            start_time = time.time()
            processing_info = {
                'enhanced_processing': False,
                'pose_controlled': False,
                'sam_used': False,
                'controlnet_used': False,
                'processing_time': 0,
                'success': False,
                'method': 'basic'
            }
            
            # Load images
            user_image = cv2.imread(user_image_path)
            jewelry_image = cv2.imread(jewelry_image_path)
            
            if user_image is None or jewelry_image is None:
                logger.error("Failed to load images")
                return None, processing_info
            
            # Step 1: Perform basic jewelry placement
            logger.info("Performing basic jewelry placement...")
            basic_result, placement_info = self.process_image_with_jewelry(
                user_image_path, jewelry_image_path, jewelry_type, output_path,
                remove_background=True, show_markers=False, size_multiplier=size_multiplier,
                auto_save=False
            )
            
            if basic_result is None:
                logger.error("Basic jewelry placement failed")
                return None, processing_info
            
            # Step 2: Enhanced processing if available
            if self.use_enhanced_processing and self.enhanced_processor:
                logger.info("Applying enhanced inpainting...")
                enhanced_result, enhanced_info = self.enhanced_processor.process_with_pose_control(
                    user_image, jewelry_image, jewelry_type, custom_prompt, enhancement_strength
                )
                
                if enhanced_result is not None:
                    processing_info.update({
                        'enhanced_processing': True,
                        'pose_controlled': enhanced_info.get('pose_detected', False),
                        'sam_used': enhanced_info.get('sam_used', False),
                        'controlnet_used': enhanced_info.get('controlnet_used', False),
                        'method': 'enhanced'
                    })
                    
                    # Save enhanced result
                    enhanced_output_path = output_path.replace('.jpg', '_enhanced.jpg')
                    cv2.imwrite(enhanced_output_path, enhanced_result)
                    
                    processing_info['processing_time'] = time.time() - start_time
                    processing_info['success'] = True
                    
                    return enhanced_result, processing_info
                else:
                    logger.warning("Enhanced processing failed, using basic result")
            
            # Fallback to basic result
            processing_info['method'] = 'basic'
            processing_info['success'] = True
            processing_info['processing_time'] = time.time() - start_time
            
            return basic_result, processing_info
            
        except Exception as e:
            logger.error(f"Error in enhanced processing: {e}")
            processing_info['error'] = str(e)
            return None, processing_info
    
    def process_batch_with_enhancement(self,
                                     image_pairs: List[Tuple[str, str]],
                                     jewelry_types: List[str],
                                     output_dir: str,
                                     custom_prompts: List[str] = None,
                                     enhancement_strength: float = 0.7) -> List[Dict]:
        """
        Process multiple image pairs with enhancement
        
        Args:
            image_pairs: List of (user_image_path, jewelry_image_path) tuples
            jewelry_types: List of jewelry types for each pair
            output_dir: Output directory for results
            custom_prompts: List of custom prompts (optional)
            enhancement_strength: Enhancement strength for all images
            
        Returns:
            List of processing results
        """
        results = []
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        for i, ((user_path, jewelry_path), jewelry_type) in enumerate(zip(image_pairs, jewelry_types)):
            try:
                logger.info(f"Processing image pair {i+1}/{len(image_pairs)}")
                
                # Generate output path
                output_filename = f"result_{int(time.time())}_{i}.jpg"
                output_path = os.path.join(output_dir, output_filename)
                
                # Get custom prompt if available
                custom_prompt = custom_prompts[i] if custom_prompts and i < len(custom_prompts) else None
                
                # Process image
                result_image, processing_info = self.process_image_with_enhanced_inpainting(
                    user_path, jewelry_path, jewelry_type, output_path,
                    custom_prompt, enhancement_strength
                )
                
                # Add file info
                processing_info['output_file'] = output_path
                processing_info['input_files'] = {
                    'user_image': user_path,
                    'jewelry_image': jewelry_path
                }
                
                results.append(processing_info)
                
            except Exception as e:
                logger.error(f"Error processing image pair {i+1}: {e}")
                results.append({
                    'success': False,
                    'error': str(e),
                    'input_files': {
                        'user_image': user_path,
                        'jewelry_image': jewelry_path
                    }
                })
        
        return results
    
    def get_processing_capabilities(self) -> Dict:
        """
        Get information about processing capabilities
        
        Returns:
            Dictionary with capability information
        """
        capabilities = {
            'enhanced_processing': self.use_enhanced_processing,
            'pose_detection': False,
            'sam_segmentation': False,
            'controlnet': False,
            'basic_processing': True
        }
        
        if self.enhanced_processor:
            capabilities.update({
                'pose_detection': True,
                'sam_segmentation': self.enhanced_processor.use_sam,
                'controlnet': self.enhanced_processor.controlnet_available
            })
        
        return capabilities
    
    def cleanup(self):
        """Clean up resources"""
        if self.enhanced_processor:
            self.enhanced_processor.cleanup()
        super().cleanup() if hasattr(super(), 'cleanup') else None
