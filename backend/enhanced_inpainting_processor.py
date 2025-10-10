"""
Enhanced Inpainting Processor with Pose Control
Integrates pose detection, SAM, and ControlNet for advanced inpainting
"""

import cv2
import numpy as np
import os
import json
import time
import requests
import base64
from typing import Dict, List, Tuple, Optional
from PIL import Image
import io
import logging

from enhanced_pose_detector import EnhancedPoseDetector
from jewelry_result_processor import JewelryResultProcessor
from enhanced_masking_system import EnhancedMaskingSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EnhancedInpaintingProcessor:
    """
    Enhanced inpainting processor with pose control and SAM integration
    """
    
    def __init__(self, 
                 sd_api_url: str = "http://10.100.20.76:7860",
                 use_controlnet: bool = True,
                 use_sam: bool = True):
        """
        Initialize the enhanced inpainting processor
        
        Args:
            sd_api_url: Stable Diffusion API URL
            use_controlnet: Whether to use ControlNet for pose control
            use_sam: Whether to use SAM for mask generation
        """
        self.sd_api_url = sd_api_url
        self.use_controlnet = use_controlnet
        self.use_sam = use_sam
        
        # Initialize pose detector
        self.pose_detector = EnhancedPoseDetector(use_sam=use_sam)
        
        # Initialize enhanced masking system
        self.masking_system = EnhancedMaskingSystem(sd_api_url, use_sam)
        
        # Initialize basic processor as fallback
        self.basic_processor = JewelryResultProcessor(use_sd=False)
        
        # API endpoints
        self.api_endpoints = {
            'img2img': f"{sd_api_url}/sdapi/v1/img2img",
            'controlnet_img2img': f"{sd_api_url}/controlnet/img2img",
            'txt2img': f"{sd_api_url}/sdapi/v1/txt2img"
        }
        
        # Check ControlNet availability
        if use_controlnet:
            self.controlnet_available = self._check_controlnet()
            if not self.controlnet_available:
                logger.warning("ControlNet not available, falling back to basic inpainting")
        else:
            self.controlnet_available = False
    
    def _check_controlnet(self) -> bool:
        """Check if ControlNet is available in the SD API"""
        try:
            response = requests.get(f"{self.sd_api_url}/controlnet/version", timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"ControlNet check failed: {e}")
            return False
    
    def process_with_pose_control(self,
                                user_image: np.ndarray,
                                jewelry_image: np.ndarray,
                                jewelry_type: str,
                                custom_prompt: str = None,
                                enhancement_strength: float = 0.7) -> Tuple[Optional[np.ndarray], Dict]:
        """
        Process jewelry try-on with pose control and enhanced inpainting
        
        Args:
            user_image: User's image (BGR format)
            jewelry_image: Jewelry image (BGR format)
            jewelry_type: Type of jewelry
            custom_prompt: Custom prompt for inpainting
            enhancement_strength: Strength of enhancement (0.0-1.0)
            
        Returns:
            Tuple of (result_image, processing_info)
        """
        try:
            start_time = time.time()
            processing_info = {
                'pose_detected': False,
                'mask_generated': False,
                'controlnet_used': False,
                'sam_used': False,
                'processing_time': 0,
                'success': False
            }
            
            # Step 1: Detect pose
            logger.info("Detecting pose...")
            pose_info = self.pose_detector.detect_pose_keypoints(user_image)
            
            if pose_info:
                processing_info['pose_detected'] = True
                logger.info("Pose detected successfully")
            else:
                logger.warning("Pose detection failed, using fallback method")
            
            # Step 2: Generate mask
            logger.info("Generating mask...")
            mask = self._generate_mask(user_image, jewelry_type, pose_info, custom_prompt, jewelry_image)
            
            if mask is not None:
                processing_info['mask_generated'] = True
                logger.info("Mask generated successfully")
            else:
                logger.error("Mask generation failed")
                return None, processing_info
            
            # Step 3: Perform inpainting
            logger.info("Performing inpainting...")
            result_image = self._perform_inpainting(
                user_image, mask, jewelry_type, pose_info, custom_prompt, enhancement_strength
            )
            
            if result_image is not None:
                processing_info['success'] = True
                logger.info("Inpainting completed successfully")
            else:
                logger.error("Inpainting failed")
                return None, processing_info
            
            processing_info['processing_time'] = time.time() - start_time
            return result_image, processing_info
            
        except Exception as e:
            logger.error(f"Error in pose-controlled processing: {e}")
            processing_info['error'] = str(e)
            return None, processing_info
    
    def _generate_mask(self, 
                      image: np.ndarray, 
                      jewelry_type: str, 
                      pose_info: Optional[Dict],
                      custom_prompt: str = None,
                      ornament_image: np.ndarray = None) -> Optional[np.ndarray]:
        """
        Generate enhanced mask using paper's techniques
        """
        try:
            # Use enhanced masking system if ornament image is available
            if ornament_image is not None:
                logger.info("Using enhanced masking system with paper's techniques")
                refined_mask, reference_mask, processing_info = self.masking_system.process_enhanced_masking(
                    image, ornament_image, jewelry_type
                )
                
                if refined_mask is not None:
                    logger.info(f"Enhanced mask generated: {processing_info}")
                    return refined_mask
                else:
                    logger.warning("Enhanced masking failed, falling back to basic method")
            
            # Fallback to original method
            logger.info("Using fallback mask generation")
            
            # Try SAM first if available
            if self.use_sam and custom_prompt:
                logger.info("Using SAM for mask generation")
                mask = self.pose_detector.generate_sam_mask(image, custom_prompt, jewelry_type)
                if mask is not None:
                    return mask
            
            # Fallback to pose-based mask generation
            logger.info("Using pose-based mask generation")
            mask = self.pose_detector.generate_jewelry_region_mask(image, jewelry_type, pose_info)
            
            if mask is not None:
                # Refine mask
                mask = self._refine_mask(mask, jewelry_type)
                return mask
            
            return None
            
        except Exception as e:
            logger.error(f"Error generating mask: {e}")
            return None
    
    def _refine_mask(self, mask: np.ndarray, jewelry_type: str) -> np.ndarray:
        """
        Refine the generated mask
        """
        try:
            # Apply morphological operations to smooth the mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Apply Gaussian blur for smoother edges
            mask = cv2.GaussianBlur(mask, (5, 5), 0)
            
            # Threshold to ensure binary mask
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
            return mask
            
        except Exception as e:
            logger.error(f"Error refining mask: {e}")
            return mask
    
    def _perform_inpainting(self,
                          image: np.ndarray,
                          mask: np.ndarray,
                          jewelry_type: str,
                          pose_info: Optional[Dict],
                          custom_prompt: str,
                          enhancement_strength: float) -> Optional[np.ndarray]:
        """
        Perform inpainting with pose control
        """
        try:
            # Create enhanced prompt
            enhanced_prompt = self._create_enhanced_prompt(custom_prompt, jewelry_type)
            
            # Try ControlNet inpainting first
            if self.controlnet_available and pose_info:
                logger.info("Using ControlNet inpainting")
                result = self._controlnet_inpaint(image, mask, enhanced_prompt, pose_info, enhancement_strength)
                if result is not None:
                    return result
            
            # Fallback to basic inpainting
            logger.info("Using basic inpainting")
            return self._basic_inpaint(image, mask, enhanced_prompt, enhancement_strength)
            
        except Exception as e:
            logger.error(f"Error in inpainting: {e}")
            return None
    
    def _create_enhanced_prompt(self, custom_prompt: str, jewelry_type: str) -> str:
        """
        Create enhanced prompt for inpainting
        """
        jewelry_descriptions = {
    'necklace': 'ultra-realistic 4K image of a person wearing an elegant luxury necklace, perfectly aligned on the neck, lifelike lighting, high detail, premium jewelry photography, natural skin reflection, cinematic tone, professional portrait style',
    'earring': 'ultra-realistic 4K portrait of a person wearing beautiful luxury earrings, natural ear alignment, detailed jewelry shine, lifelike lighting, high-end fashion photography, soft focus background, visible skin texture',
    'ring': '4K close-up of a hand wearing an elegant luxury ring, realistic skin tone, precise jewelry reflection, macro photography quality, lifelike lighting, fine metal and gemstone details, natural posture',
    'bracelet': '4K image of a wrist wearing a stylish luxury bracelet, realistic lighting, detailed jewelry reflections, lifelike skin contact, premium fashion shoot style, soft background blur, photo-realistic rendering',
    'bindi': '4K portrait showing a decorative traditional bindi placed naturally on the forehead, elegant jewelry detail, realistic lighting, cultural beauty portrait, high-quality detail, natural skin and expression',
    'nose_ring': '4K portrait of a person wearing an elegant nose ring, realistic facial lighting, fine jewelry details, natural reflection, lifelike depth, premium fashion photography quality, balanced shadows and highlights'
    }

        
        base_prompt = custom_prompt or f"wearing {jewelry_type}"
        jewelry_desc = jewelry_descriptions.get(jewelry_type, 'jewelry')
        
        return f"{base_prompt}, {jewelry_desc}, professional photography, high resolution"
    
    def _controlnet_inpaint(self,
                           image: np.ndarray,
                           mask: np.ndarray,
                           prompt: str,
                           pose_info: Dict,
                           enhancement_strength: float) -> Optional[np.ndarray]:
        """
        Perform inpainting with ControlNet pose control
        """
        try:
            # Create pose control image
            pose_control = self.pose_detector.create_pose_control_image(image, pose_info)
            
            # Prepare API request
            payload = {
                "init_images": [self._encode_image(image)],
                "mask": self._encode_image(mask),
                "prompt": prompt,
                "negative_prompt": "blurry, low quality, distorted, deformed, ugly, bad anatomy",
                "steps": 25,
                "cfg_scale": 7.5,
                "denoising_strength": enhancement_strength,
                "width": image.shape[1],
                "height": image.shape[0],
                "controlnet_units": [{
                    "input_image": self._encode_image(pose_control),
                    "model": "control_v11p_sd15_openpose",
                    "weight": 1.0,
                    "guidance_start": 0.0,
                    "guidance_end": 1.0,
                    "pixel_perfect": True
                }]
            }
            
            # Send request
            response = requests.post(
                self.api_endpoints['controlnet_img2img'],
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                if 'images' in result and len(result['images']) > 0:
                    return self._decode_image(result['images'][0])
            
            logger.warning("ControlNet inpainting failed, falling back to basic inpainting")
            return None
            
        except Exception as e:
            logger.error(f"Error in ControlNet inpainting: {e}")
            return None
    
    def _basic_inpaint(self,
                      image: np.ndarray,
                      mask: np.ndarray,
                      prompt: str,
                      enhancement_strength: float) -> Optional[np.ndarray]:
        """
        Perform basic inpainting without ControlNet
        """
        try:
            # Prepare API request
            payload = {
                "init_images": [self._encode_image(image)],
                "mask": self._encode_image(mask),
                "prompt": prompt,
                "negative_prompt": "blurry, low quality, distorted, deformed, ugly, bad anatomy",
                "steps": 20,
                "cfg_scale": 7.0,
                "denoising_strength": enhancement_strength,
                "width": image.shape[1],
                "height": image.shape[0]
            }
            
            # Send request
            response = requests.post(
                self.api_endpoints['img2img'],
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                if 'images' in result and len(result['images']) > 0:
                    return self._decode_image(result['images'][0])
            
            logger.error("Basic inpainting failed")
            return None
            
        except Exception as e:
            logger.error(f"Error in basic inpainting: {e}")
            return None
    
    def _encode_image(self, image: np.ndarray) -> str:
        """Encode image to base64 string"""
        try:
            # Convert BGR to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            # Convert to PIL Image
            pil_image = Image.fromarray(image_rgb)
            
            # Encode to base64
            buffer = io.BytesIO()
            pil_image.save(buffer, format='PNG')
            img_str = base64.b64encode(buffer.getvalue()).decode()
            
            return img_str
            
        except Exception as e:
            logger.error(f"Error encoding image: {e}")
            return ""
    
    def _decode_image(self, img_str: str) -> Optional[np.ndarray]:
        """Decode base64 string to image"""
        try:
            # Decode base64
            img_data = base64.b64decode(img_str)
            
            # Convert to PIL Image
            pil_image = Image.open(io.BytesIO(img_data))
            
            # Convert to numpy array
            image = np.array(pil_image)
            
            # Convert RGB to BGR if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            return image
            
        except Exception as e:
            logger.error(f"Error decoding image: {e}")
            return None
    
    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'pose_detector'):
            self.pose_detector.cleanup()
        if hasattr(self, 'masking_system'):
            self.masking_system.cleanup()
