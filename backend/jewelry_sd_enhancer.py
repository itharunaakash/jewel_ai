"""
Stable Diffusion Jewelry Enhancement Layer
Uses SD to perfect jewelry placement based on jewelry_tryon_clean.py output
"""

import requests
import json
import base64
import cv2
import numpy as np
import os
import time
from typing import Dict, List, Tuple, Optional
from PIL import Image
import io

class JewelrySDEnhancer:
    """
    Stable Diffusion integration for perfecting jewelry placement
    Uses SD API to enhance jewelry positioning and realism
    """
    
    def __init__(self, sd_api_url: str = "http://10.100.20.76:7860"):
        self.sd_api_url = sd_api_url
        self.api_endpoints = {
            'txt2img': f"{sd_api_url}/sdapi/v1/txt2img",
            'img2img': f"{sd_api_url}/sdapi/v1/img2img",
            'controlnet': f"{sd_api_url}/controlnet/detect",
            'upscale': f"{sd_api_url}/sdapi/v1/extra-single-image"
        }
        
        # Test API connection
        self._test_connection()
    
    def _test_connection(self):
        """Test connection to Stable Diffusion API"""
        try:
            response = requests.get(f"{self.sd_api_url}/sdapi/v1/options", timeout=10)
            if response.status_code == 200:
                print(f"SUCCESS: Connected to SD API at {self.sd_api_url}")
            else:
                print(f"WARNING: SD API responded with status {response.status_code}")
        except Exception as e:
            print(f"ERROR: Failed to connect to SD API: {str(e)}")
            print("Please ensure Stable Diffusion is running on the specified URL")
    
    def image_to_base64(self, image: np.ndarray) -> str:
        """Convert OpenCV image to base64 string"""
        try:
            # Convert BGR to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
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
    
    def base64_to_image(self, base64_str: str) -> np.ndarray:
        """Convert base64 string to OpenCV image"""
        try:
            # Decode base64
            img_data = base64.b64decode(base64_str)
            
            # Convert to PIL Image
            pil_image = Image.open(io.BytesIO(img_data))
            
            # Convert to OpenCV format
            image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            return image
        except Exception as e:
            print(f"Error converting base64 to image: {str(e)}")
            return None
    
    def enhance_jewelry_placement(self, 
                                original_image: np.ndarray,
                                jewelry_placement_image: np.ndarray,
                                jewelry_type: str,
                                enhancement_prompt: str = None,
                                strength: float = 0.7,
                                steps: int = 20) -> Tuple[np.ndarray, Dict]:
        """
        Enhance jewelry placement using Stable Diffusion img2img
        
        Args:
            original_image: Clean original image (from jewelry_tryon_clean.py)
            jewelry_placement_image: Image with jewelry placed
            jewelry_type: Type of jewelry being enhanced
            enhancement_prompt: Custom prompt for SD enhancement
            strength: How much to modify the image (0.0-1.0)
            steps: Number of diffusion steps
        
        Returns:
            Tuple of (enhanced_image, enhancement_info)
        """
        try:
            print(f"\n=== SD JEWELRY ENHANCEMENT ===")
            print(f"Enhancing {jewelry_type} placement with Stable Diffusion")
            
            # Generate enhancement prompt if not provided
            if not enhancement_prompt:
                enhancement_prompt = self._generate_enhancement_prompt(jewelry_type)
            
            print(f"Enhancement prompt: {enhancement_prompt}")
            
            # Convert image to base64
            image_b64 = self.image_to_base64(jewelry_placement_image)
            if not image_b64:
                raise Exception("Failed to convert image to base64")
            
            # Prepare img2img request
            payload = {
                "init_images": [image_b64],
                "prompt": enhancement_prompt,
                "negative_prompt": self._get_negative_prompt(jewelry_type),
                "denoising_strength": strength,
                "steps": steps,
                "cfg_scale": 7.5,
                "width": jewelry_placement_image.shape[1],
                "height": jewelry_placement_image.shape[0],
                "sampler_name": "DPM++ 2M Karras",
                "batch_size": 1,
                "n_iter": 1,
                "seed": -1,
                "restore_faces": True,
                "tiling": False,
                "resize_mode": 0,
                "inpaint_full_res": False,
                "inpaint_full_res_padding": 0,
                "inpainting_fill": 0,
                "inpainting_mask_invert": 0,
                "initial_noise_multiplier": 1.0,
                "styles": [],
                "subseed": -1,
                "subseed_strength": 0,
                "seed_resize_from_h": -1,
                "seed_resize_from_w": -1,
                "sampler_index": "DPM++ 2M Karras"
            }
            
            print(f"Sending request to SD API...")
            
            # Send request to SD API
            response = requests.post(
                self.api_endpoints['img2img'],
                json=payload,
                timeout=300  # 5 minutes timeout
            )
            
            if response.status_code != 200:
                raise Exception(f"SD API error: {response.status_code} - {response.text}")
            
            # Parse response
            result = response.json()
            
            if 'images' not in result or not result['images']:
                raise Exception("No images returned from SD API")
            
            # Convert result back to image
            enhanced_image_b64 = result['images'][0]
            enhanced_image = self.base64_to_image(enhanced_image_b64)
            
            if enhanced_image is None:
                raise Exception("Failed to convert SD result to image")
            
            # Prepare enhancement info
            enhancement_info = {
                'jewelry_type': jewelry_type,
                'enhancement_prompt': enhancement_prompt,
                'strength': strength,
                'steps': steps,
                'api_response': {
                    'info': result.get('info', ''),
                    'parameters': result.get('parameters', {})
                }
            }
            
            print(f"SUCCESS: SD enhancement completed successfully!")
            return enhanced_image, enhancement_info
            
        except Exception as e:
            print(f"ERROR: Error in SD enhancement: {str(e)}")
            return None, {}
    
    def _generate_enhancement_prompt(self, jewelry_type: str) -> str:
        """Generate enhancement prompt based on jewelry type"""
        prompts = {
            'earring': "beautiful earrings, perfect positioning, realistic jewelry, high quality, detailed, professional photography, natural lighting, elegant",
            'nose_ring': "stylish nose ring, perfect placement, realistic jewelry, high quality, detailed, professional photography, natural lighting, elegant",
            'bindi': "traditional bindi, perfect forehead placement, realistic jewelry, high quality, detailed, professional photography, natural lighting, elegant",
            'necklace': "elegant necklace, perfect neck positioning, realistic jewelry, high quality, detailed, professional photography, natural lighting, sophisticated",
            'bracelet': "beautiful bracelet, perfect wrist placement, realistic jewelry, high quality, detailed, professional photography, natural lighting, elegant",
            'ring': "stunning ring, perfect finger placement, realistic jewelry, high quality, detailed, professional photography, natural lighting, elegant",
            'watch': "luxury watch, perfect wrist placement, realistic jewelry, high quality, detailed, professional photography, natural lighting, sophisticated"
        }
        
        base_prompt = prompts.get(jewelry_type, "realistic jewelry, perfect placement, high quality, detailed")
        
        return f"{base_prompt}, photorealistic, 8k resolution, professional jewelry photography, perfect lighting, natural skin texture, realistic materials"
    
    def _get_negative_prompt(self, jewelry_type: str) -> str:
        """Generate negative prompt to avoid unwanted artifacts"""
        return "blurry, low quality, distorted, unnatural, fake, artificial, poorly positioned, bad lighting, amateur photography, unrealistic, deformed, ugly, low resolution, pixelated, artifacts"
    
    def batch_enhance_jewelry(self, 
                            image_path: str,
                            jewelry_configs: List[Dict],
                            output_dir: str = "sd_enhanced_results",
                            enhancement_strength: float = 0.7) -> List[Dict]:
        """
        Batch enhance multiple jewelry types using SD
        
        Args:
            image_path: Path to original image
            jewelry_configs: List of jewelry configurations
            output_dir: Output directory for enhanced images
            enhancement_strength: Strength of SD enhancement
        
        Returns:
            List of enhancement results
        """
        try:
            os.makedirs(output_dir, exist_ok=True)
            results = []
            
            print(f"\n=== SD BATCH JEWELRY ENHANCEMENT ===")
            print(f"Enhancing {len(jewelry_configs)} jewelry types with Stable Diffusion")
            
            # Load original image
            original_image = cv2.imread(image_path)
            if original_image is None:
                raise Exception(f"Failed to load image: {image_path}")
            
            for i, config in enumerate(jewelry_configs):
                jewelry_type = config['jewelry_type']
                jewelry_image_path = config.get('jewelry_image_path', '')
                
                print(f"\n--- Enhancing {jewelry_type} ({i+1}/{len(jewelry_configs)}) ---")
                
                # Load jewelry placement image (from jewelry_tryon_clean.py output)
                jewelry_placement_image = cv2.imread(jewelry_image_path)
                if jewelry_placement_image is None:
                    print(f"WARNING: Skipping {jewelry_type} - image not found: {jewelry_image_path}")
                    continue
                
                # Enhance with SD
                enhanced_image, enhancement_info = self.enhance_jewelry_placement(
                    original_image, jewelry_placement_image, jewelry_type, 
                    strength=enhancement_strength
                )
                
                if enhanced_image is not None:
                    # Save enhanced image
                    base_name = os.path.splitext(os.path.basename(image_path))[0]
                    output_path = os.path.join(output_dir, f"{base_name}_{jewelry_type}_sd_enhanced.jpg")
                    cv2.imwrite(output_path, enhanced_image)
                    
                    # Save enhancement info
                    info_path = output_path.replace('.jpg', '_info.json')
                    with open(info_path, 'w') as f:
                        json.dump(enhancement_info, f, indent=2)
                    
                    results.append({
                        'jewelry_type': jewelry_type,
                        'enhanced_image_path': output_path,
                        'enhancement_info': enhancement_info
                    })
                    
                    print(f"SUCCESS: {jewelry_type} enhanced and saved: {output_path}")
                else:
                    print(f"FAILED: {jewelry_type} enhancement failed")
            
            print(f"\n=== SD BATCH ENHANCEMENT COMPLETE ===")
            print(f"Successfully enhanced: {len(results)}/{len(jewelry_configs)} jewelry types")
            print(f"Results saved in: {output_dir}")
            
            return results
            
        except Exception as e:
            print(f"ERROR: Error in SD batch enhancement: {str(e)}")
            return []
    
    def create_jewelry_mask(self, image: np.ndarray, jewelry_positions: List[Dict]) -> np.ndarray:
        """
        Create mask for jewelry areas to guide SD enhancement
        
        Args:
            image: Input image
            jewelry_positions: List of jewelry position data
        
        Returns:
            Mask image for SD inpainting
        """
        try:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            
            for pos in jewelry_positions:
                x, y = pos['x'], pos['y']
                jewelry_type = pos['jewelry_type']
                
                # Create circular mask around jewelry position
                radius = self._get_jewelry_radius(jewelry_type)
                cv2.circle(mask, (x, y), radius, 255, -1)
            
            return mask
            
        except Exception as e:
            print(f"Error creating jewelry mask: {str(e)}")
            return np.zeros(image.shape[:2], dtype=np.uint8)
    
    def _get_jewelry_radius(self, jewelry_type: str) -> int:
        """Get appropriate radius for jewelry mask based on type"""
        radii = {
            'earring': 30,
            'nose_ring': 15,
            'bindi': 20,
            'necklace': 80,
            'bracelet': 40,
            'ring': 25,
            'watch': 50
        }
        return radii.get(jewelry_type, 30)
    
    def upscale_enhanced_image(self, image: np.ndarray, scale_factor: float = 2.0) -> np.ndarray:
        """
        Upscale enhanced image using SD upscaling
        
        Args:
            image: Enhanced image to upscale
            scale_factor: Upscaling factor
        
        Returns:
            Upscaled image
        """
        try:
            print(f"Upscaling image by {scale_factor}x...")
            
            # Convert to base64
            image_b64 = self.image_to_base64(image)
            if not image_b64:
                raise Exception("Failed to convert image to base64")
            
            # Prepare upscale request
            payload = {
                "image": image_b64,
                "resize_mode": 0,
                "show_extras_results": True,
                "gfpgan_visibility": 0,
                "codeformer_visibility": 0,
                "codeformer_weight": 0,
                "upscaling_resize": scale_factor,
                "upscaling_resize_w": int(image.shape[1] * scale_factor),
                "upscaling_resize_h": int(image.shape[0] * scale_factor),
                "upscaling_crop": True,
                "upscaler_1": "R-ESRGAN 4x+",
                "upscaler_2": "None",
                "extras_upscaler_2_visibility": 0,
                "upscale_first": False
            }
            
            # Send request
            response = requests.post(
                self.api_endpoints['upscale'],
                json=payload,
                timeout=300
            )
            
            if response.status_code != 200:
                raise Exception(f"Upscale API error: {response.status_code}")
            
            result = response.json()
            if 'image' not in result:
                raise Exception("No upscaled image returned")
            
            # Convert back to image
            upscaled_image = self.base64_to_image(result['image'])
            
            if upscaled_image is not None:
                print(f"SUCCESS: Image upscaled successfully!")
                return upscaled_image
            else:
                raise Exception("Failed to convert upscaled image")
                
        except Exception as e:
            print(f"ERROR: Error upscaling image: {str(e)}")
            return image

def main():
    """
    Main function for testing SD enhancement
    """
    print("=== STABLE DIFFUSION JEWELRY ENHANCER ===")
    print("This module enhances jewelry placement using Stable Diffusion AI")
    print("Make sure your SD API is running at http://10.100.20.76:7860")
    print("=" * 60)
    
    # Initialize SD enhancer
    enhancer = JewelrySDEnhancer("http://10.100.20.76:7860")
    
    # Example usage
    print("\nExample usage:")
    print("1. Single image enhancement:")
    print("   enhancer = JewelrySDEnhancer('http://10.100.20.76:7860')")
    print("   enhanced_img, info = enhancer.enhance_jewelry_placement(")
    print("       original_img, jewelry_img, 'earring')")
    print("")
    print("2. Batch enhancement:")
    print("   jewelry_configs = [")
    print("       {'jewelry_type': 'earring', 'jewelry_image_path': 'earring_result.jpg'},")
    print("       {'jewelry_type': 'necklace', 'jewelry_image_path': 'necklace_result.jpg'}")
    print("   ]")
    print("   results = enhancer.batch_enhance_jewelry('face.jpg', jewelry_configs)")
    print("")
    print("3. Integration with jewelry_tryon_clean.py:")
    print("   # First run jewelry_tryon_clean.py to get jewelry placement")
    print("   # Then use this module to enhance the results with SD")

if __name__ == "__main__":
    main()
