"""
Jewelry Inpainting System
Detects necklace region and creates masks for inpainting with Stable Diffusion
"""

import cv2
import numpy as np
import os
import json
from typing import Tuple, Dict, List, Optional
import requests
import base64
from PIL import Image
import io

from enhanced_masking_system import EnhancedMaskingSystem
from iterative_mask_refiner import IterativeMaskRefiner
from attention_guidance_system import AttentionGuidanceSystem

class JewelryInpainting:
    """
    Inpainting system for jewelry regions using Stable Diffusion
    """
    
    def __init__(self, sd_api_url: str = "http://10.100.20.76:7860"):
        self.sd_api_url = sd_api_url
        self.api_endpoints = {
            'inpaint': f"{sd_api_url}/sdapi/v1/img2img",
            'txt2img': f"{sd_api_url}/sdapi/v1/txt2img"
        }
        
        # Initialize enhanced masking system
        self.masking_system = EnhancedMaskingSystem(sd_api_url, use_sam=True)
        
        # Initialize advanced components
        self.mask_refiner = IterativeMaskRefiner(self.masking_system)
        self.attention_guidance = AttentionGuidanceSystem(sd_api_url)
    
    def detect_necklace_region(self, image: np.ndarray, placement_info: Dict) -> np.ndarray:
        """
        Detect necklace region based on placement information
        
        Args:
            image: Input image
            placement_info: Jewelry placement information
            
        Returns:
            Binary mask of necklace region
        """
        try:
            height, width = image.shape[:2]
            mask = np.zeros((height, width), dtype=np.uint8)
            
            if 'positions' in placement_info:
                positions = placement_info['positions']
                
                for pos in positions:
                    if 'center' in pos:
                        center = pos['center']
                        scale = pos.get('scale', 1.0)
                        
                        # Create elliptical mask for necklace region
                        x, y = int(center[0]), int(center[1])
                        
                        # Calculate ellipse dimensions based on scale
                        major_axis = int(200 * scale)  # Width of necklace area
                        minor_axis = int(100 * scale)  # Height of necklace area
                        
                        # Draw ellipse mask
                        cv2.ellipse(mask, (x, y), (major_axis, minor_axis), 0, 0, 360, 255, -1)
                        
                        # Add some padding around the necklace
                        kernel = np.ones((20, 20), np.uint8)
                        mask = cv2.dilate(mask, kernel, iterations=1)
            
            return mask
            
        except Exception as e:
            print(f"Error detecting necklace region: {str(e)}")
            return np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
    
    def create_inpaint_mask(self, image: np.ndarray, jewelry_type: str, placement_info: Dict) -> np.ndarray:
        """
        Create inpainting mask for specific jewelry type
        
        Args:
            image: Input image
            jewelry_type: Type of jewelry
            placement_info: Placement information
            
        Returns:
            Binary mask for inpainting
        """
        try:
            height, width = image.shape[:2]
            mask = np.zeros((height, width), dtype=np.uint8)
            
            if jewelry_type == 'necklace':
                mask = self.detect_necklace_region(image, placement_info)
            elif jewelry_type == 'earring':
                mask = self.detect_earring_regions(image, placement_info)
            elif jewelry_type == 'ring':
                mask = self.detect_ring_regions(image, placement_info)
            elif jewelry_type == 'bracelet':
                mask = self.detect_bracelet_regions(image, placement_info)
            else:
                # Default to necklace region detection
                mask = self.detect_necklace_region(image, placement_info)
            
            return mask
            
        except Exception as e:
            print(f"Error creating inpaint mask: {str(e)}")
            return np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
    
    def detect_earring_regions(self, image: np.ndarray, placement_info: Dict) -> np.ndarray:
        """Detect earring regions for inpainting"""
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        
        if 'positions' in placement_info:
            positions = placement_info['positions']
            
            for pos in positions:
                if 'center' in pos:
                    center = pos['center']
                    scale = pos.get('scale', 1.0)
                    
                    x, y = int(center[0]), int(center[1])
                    radius = int(50 * scale)
                    
                    # Draw circular mask for earring
                    cv2.circle(mask, (x, y), radius, 255, -1)
        
        return mask
    
    def detect_ring_regions(self, image: np.ndarray, placement_info: Dict) -> np.ndarray:
        """Detect ring regions for inpainting"""
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        
        if 'positions' in placement_info:
            positions = placement_info['positions']
            
            for pos in positions:
                if 'center' in pos:
                    center = pos['center']
                    scale = pos.get('scale', 1.0)
                    
                    x, y = int(center[0]), int(center[1])
                    radius = int(30 * scale)
                    
                    # Draw circular mask for ring
                    cv2.circle(mask, (x, y), radius, 255, -1)
        
        return mask
    
    def detect_bracelet_regions(self, image: np.ndarray, placement_info: Dict) -> np.ndarray:
        """Detect bracelet regions for inpainting"""
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        
        if 'positions' in placement_info:
            positions = placement_info['positions']
            
            for pos in positions:
                if 'center' in pos:
                    center = pos['center']
                    scale = pos.get('scale', 1.0)
                    
                    x, y = int(center[0]), int(center[1])
                    # Create rectangular mask for bracelet
                    w, h = int(80 * scale), int(40 * scale)
                    cv2.rectangle(mask, (x-w//2, y-h//2), (x+w//2, y+h//2), 255, -1)
        
        return mask
    
    def create_enhanced_inpaint_mask(self, model_image: np.ndarray, ornament_image: np.ndarray, 
                                   jewelry_type: str) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Create enhanced inpainting mask using paper's techniques
        
        Args:
            model_image: Model/person image
            ornament_image: Ornament image
            jewelry_type: Type of jewelry
            
        Returns:
            Tuple of (enhanced_mask, reference_mask, processing_info)
        """
        try:
            print(f"\n=== CREATING ENHANCED INPAINT MASK ===")
            print(f"Jewelry type: {jewelry_type}")
            
            # Use enhanced masking system
            enhanced_mask, reference_mask, processing_info = self.masking_system.process_enhanced_masking(
                model_image, ornament_image, jewelry_type
            )
            
            if enhanced_mask is not None:
                print(f"Enhanced mask created successfully")
                print(f"Mask area: {np.sum(enhanced_mask > 0)} pixels")
                return enhanced_mask, reference_mask, processing_info
            else:
                print("Enhanced masking failed, using fallback method")
                fallback_mask = self.create_inpaint_mask(model_image, jewelry_type, {})
                return fallback_mask, None, {'fallback_used': True}
                
        except Exception as e:
            print(f"Error creating enhanced inpaint mask: {str(e)}")
            fallback_mask = self.create_inpaint_mask(model_image, jewelry_type, {})
            return fallback_mask, None, {'error': str(e), 'fallback_used': True}
    
    def inpaint_with_sd(self, image: np.ndarray, mask: np.ndarray, 
                       jewelry_type: str, prompt: str = None) -> Tuple[np.ndarray, Dict]:
        """
        Inpaint the masked region using Stable Diffusion
        
        Args:
            image: Input image
            mask: Inpainting mask
            jewelry_type: Type of jewelry
            prompt: Custom prompt for inpainting
            
        Returns:
            Tuple of (inpainted_image, processing_info)
        """
        try:
            print(f"\n=== INPAINTING WITH SD ===")
            print(f"Jewelry type: {jewelry_type}")
            print(f"Mask area: {np.sum(mask > 0)} pixels")
            
            # Generate inpainting prompt if not provided
            if prompt is None:
                prompt = self._generate_inpaint_prompt(jewelry_type)
            
            print(f"Inpainting prompt: {prompt}")
            
            # Convert image to base64
            image_b64 = self._image_to_base64(image)
            mask_b64 = self._image_to_base64(mask)
            
            # Prepare SD API request with improved parameters for natural integration
            payload = {
                "init_images": [image_b64],
                "mask": mask_b64,
                "prompt": prompt,
                "negative_prompt": "blurry, low quality, distorted, deformed, ugly, bad anatomy, bad proportions, pasted on, floating, artificial, fake, unrealistic, sharp edges, harsh lighting, unnatural shadows, disconnected, isolated",
                "width": image.shape[1],
                "height": image.shape[0],
                "steps": 25,
                "cfg_scale": 8.5,
                "denoising_strength": 0.65,
                "inpaint_full_res": True,
                "inpaint_full_res_padding": 64,
                "inpainting_fill": 1,  # Fill with original
                "inpainting_mask_invert": False
            }
            
            # Send request to SD API
            print("Sending inpainting request to SD API...")
            response = requests.post(self.api_endpoints['inpaint'], json=payload, timeout=120)
            
            if response.status_code != 200:
                raise Exception(f"SD API error: {response.status_code} - {response.text}")
            
            result = response.json()
            
            if 'images' not in result or not result['images']:
                raise Exception("No images returned from SD API")
            
            # Convert result back to image
            inpainted_image = self._base64_to_image(result['images'][0])
            
            if inpainted_image is None:
                raise Exception("Failed to convert inpainted image")
            
            # Compile processing info
            processing_info = {
                'jewelry_type': jewelry_type,
                'prompt': prompt,
                'mask_area': int(np.sum(mask > 0)),
                'api_response': {
                    'status_code': response.status_code,
                    'info': result.get('info', ''),
                    'parameters': result.get('parameters', {})
                }
            }
            
            print(f"SUCCESS: Inpainting completed!")
            return inpainted_image, processing_info
            
        except Exception as e:
            print(f"Error in SD inpainting: {str(e)}")
            return None, {}
    
    def _generate_inpaint_prompt(self, jewelry_type: str) -> str:
        """Generate inpainting prompt based on jewelry type with natural integration focus"""
        prompts = {
            'necklace': "elegant gold choker necklace with peacock motifs, naturally resting on neck skin, realistic skin contact, soft shadows under jewelry, natural skin texture visible through gaps, realistic jewelry materials, professional jewelry photography, natural lighting, seamless integration with skin, realistic depth, natural skin tone matching, soft edges, photorealistic, 8k resolution, natural jewelry placement, realistic skin-jewelry interaction",
            'earring': "beautiful earrings, naturally hanging from earlobes, realistic skin contact, natural shadows, realistic jewelry materials, professional jewelry photography, natural lighting, seamless integration with skin, realistic depth, natural skin tone matching, soft edges, photorealistic, 8k resolution, natural jewelry placement, realistic skin-jewelry interaction",
            'ring': "elegant ring, naturally fitted on finger, realistic skin contact, natural shadows, realistic jewelry materials, professional jewelry photography, natural lighting, seamless integration with skin, realistic depth, natural skin tone matching, soft edges, photorealistic, 8k resolution, natural jewelry placement, realistic skin-jewelry interaction",
            'bracelet': "beautiful bracelet, naturally resting on wrist, realistic skin contact, natural shadows, realistic jewelry materials, professional jewelry photography, natural lighting, seamless integration with skin, realistic depth, natural skin tone matching, soft edges, photorealistic, 8k resolution, natural jewelry placement, realistic skin-jewelry interaction"
        }
        
        return prompts.get(jewelry_type, prompts['necklace'])
    
    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert OpenCV image to base64 string"""
        try:
            # Convert BGR to RGB
            if len(image.shape) == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            # Convert to PIL Image
            pil_image = Image.fromarray(image_rgb)
            
            # Convert to base64
            buffer = io.BytesIO()
            pil_image.save(buffer, format='PNG')
            img_str = base64.b64encode(buffer.getvalue()).decode()
            
            return img_str
            
        except Exception as e:
            print(f"Error converting image to base64: {str(e)}")
            return ""
    
    def _base64_to_image(self, img_str: str) -> np.ndarray:
        """Convert base64 string to OpenCV image"""
        try:
            # Decode base64
            img_data = base64.b64decode(img_str)
            
            # Convert to PIL Image
            pil_image = Image.open(io.BytesIO(img_data))
            
            # Convert to OpenCV format
            image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            return image
            
        except Exception as e:
            print(f"Error converting base64 to image: {str(e)}")
            return None
    
    def process_jewelry_inpainting(self, model_image: np.ndarray, ornament_image: np.ndarray,
                                 jewelry_type: str, custom_prompt: str = None) -> Tuple[np.ndarray, Dict]:
        """
        Complete jewelry inpainting pipeline with enhanced masking
        
        Args:
            model_image: Model/person image
            ornament_image: Ornament image
            jewelry_type: Type of jewelry
            custom_prompt: Custom inpainting prompt
            
        Returns:
            Tuple of (inpainted_image, processing_info)
        """
        try:
            print(f"\n=== ENHANCED JEWELRY INPAINTING PIPELINE ===")
            print(f"Processing {jewelry_type} inpainting with paper's techniques")
            
            # Step 1: Extract paper features (CLIP + ReferenceNet)
            print("Step 1: Extracting paper features (CLIP + ReferenceNet)...")
            paper_features = self.masking_system.extract_paper_features(
                model_image, ornament_image, jewelry_type
            )
            
            # Step 2: Create enhanced inpainting mask
            print("Step 2: Creating enhanced inpainting mask...")
            enhanced_mask, reference_mask, mask_info = self.create_enhanced_inpaint_mask(
                model_image, ornament_image, jewelry_type
            )
            
            if np.sum(enhanced_mask > 0) == 0:
                print("Warning: No mask area detected, using default region")
                # Create default mask around center
                h, w = model_image.shape[:2]
                center_x, center_y = w // 2, h // 2
                cv2.ellipse(enhanced_mask, (center_x, center_y), (200, 100), 0, 0, 360, 255, -1)
            
            print(f"Enhanced mask created with {np.sum(enhanced_mask > 0)} pixels")
            
            # Step 2.5: Iterative mask refinement
            print("Step 2.5: Performing iterative mask refinement...")
            if reference_mask is not None:
                refined_mask, refinement_info = self.mask_refiner.refine_mask_iteratively(
                    model_image, ornament_image, enhanced_mask, reference_mask, 
                    jewelry_type, paper_features
                )
                enhanced_mask = refined_mask
                print(f"Iterative refinement completed: {len(refinement_info['timesteps'])} timesteps")
            else:
                print("No reference mask available, skipping iterative refinement")
            
            # Step 2.6: Create attention guidance
            print("Step 2.6: Creating attention guidance...")
            attention_guidance = self.attention_guidance.create_attention_guidance(
                model_image, ornament_image, reference_mask, paper_features, jewelry_type
            )
            print(f"Attention guidance created: {list(attention_guidance.keys())}")
            
            # Step 3: Enhance inpainting prompt with attention guidance
            print("Step 3: Enhancing inpainting prompt with attention guidance...")
            enhanced_prompt = self.attention_guidance.enhance_inpainting_prompt(
                custom_prompt or self._generate_inpaint_prompt(jewelry_type),
                attention_guidance, jewelry_type
            )
            print(f"Enhanced prompt: {enhanced_prompt[:100]}...")
            
            # Step 4: Inpaint with SD using enhanced mask, paper features, and attention guidance
            print("Step 4: Inpainting with Stable Diffusion using enhanced mask, paper features, and attention guidance...")
            inpainted_image, processing_info = self.inpaint_with_sd(
                model_image, enhanced_mask, jewelry_type, enhanced_prompt
            )
            
            if inpainted_image is None:
                raise Exception("Inpainting failed")
            
            # Add enhanced mask info and paper features to processing info
            processing_info['enhanced_masking'] = {
                'mask_area': int(np.sum(enhanced_mask > 0)),
                'mask_shape': enhanced_mask.shape,
                'jewelry_type': jewelry_type,
                'reference_mask_used': reference_mask is not None,
                'mask_processing_info': mask_info
            }
            processing_info['paper_features'] = {
                'semantic_guidance': 'semantic_guidance' in paper_features,
                'ornament_features': 'ornament_features' in paper_features,
                'model_features': 'model_features' in paper_features,
                'combined_features': 'combined_features' in paper_features
            }
            processing_info['advanced_features'] = {
                'iterative_refinement': 'refinement_info' in locals(),
                'attention_guidance': list(attention_guidance.keys()),
                'enhanced_prompt': len(enhanced_prompt) > 0,
                'phase2_implementation': True
            }
            
            print(f"SUCCESS: Enhanced inpainting pipeline completed!")
            return inpainted_image, processing_info
            
        except Exception as e:
            print(f"Error in enhanced inpainting pipeline: {str(e)}")
            return None, {'error': str(e)}
    
    def process_jewelry_inpainting_legacy(self, image: np.ndarray, placement_info: Dict, 
                                         jewelry_type: str, custom_prompt: str = None) -> Tuple[np.ndarray, Dict]:
        """
        Legacy jewelry inpainting pipeline (fallback method)
        
        Args:
            image: Input image
            placement_info: Jewelry placement information
            jewelry_type: Type of jewelry
            custom_prompt: Custom inpainting prompt
            
        Returns:
            Tuple of (inpainted_image, processing_info)
        """
        try:
            print(f"\n=== LEGACY JEWELRY INPAINTING PIPELINE ===")
            print(f"Processing {jewelry_type} inpainting")
            
            # Step 1: Create inpainting mask
            print("Step 1: Creating inpainting mask...")
            mask = self.create_inpaint_mask(image, jewelry_type, placement_info)
            
            if np.sum(mask > 0) == 0:
                print("Warning: No mask area detected, using default region")
                # Create default mask around center
                h, w = image.shape[:2]
                center_x, center_y = w // 2, h // 2
                cv2.ellipse(mask, (center_x, center_y), (200, 100), 0, 0, 360, 255, -1)
            
            print(f"Mask created with {np.sum(mask > 0)} pixels")
            
            # Step 2: Inpaint with SD
            print("Step 2: Inpainting with Stable Diffusion...")
            inpainted_image, processing_info = self.inpaint_with_sd(
                image, mask, jewelry_type, custom_prompt
            )
            
            if inpainted_image is None:
                raise Exception("Inpainting failed")
            
            # Add mask info to processing info
            processing_info['mask_info'] = {
                'mask_area': int(np.sum(mask > 0)),
                'mask_shape': mask.shape,
                'jewelry_type': jewelry_type
            }
            
            print(f"SUCCESS: Legacy inpainting pipeline completed!")
            return inpainted_image, processing_info
            
        except Exception as e:
            print(f"Error in legacy inpainting pipeline: {str(e)}")
            return None, {}
    
    def test_connection(self):
        """Test connection to Stable Diffusion API"""
        try:
            response = requests.get(f"{self.sd_api_url}/sdapi/v1/options", timeout=10)
            if response.status_code == 200:
                print(f"SUCCESS: Connected to SD API at {self.sd_api_url}")
                return True
            else:
                print(f"WARNING: SD API responded with status {response.status_code}")
                return False
        except Exception as e:
            print(f"ERROR: Failed to connect to SD API: {str(e)}")
            return False

def main():
    """
    Test the inpainting system
    """
    print("=== TESTING JEWELRY INPAINTING ===")
    
    # Initialize inpainting system
    inpainter = JewelryInpainting()
    
    # Test connection
    if not inpainter.test_connection():
        print("SD API not available, testing with mock data")
        return
    
    # Test with sample data
    print("Inpainting system initialized successfully")

if __name__ == "__main__":
    main()
