"""
Complete Jewelry Try-On Pipeline with Stable Diffusion Enhancement
Integrates jewelry_tryon_clean.py with SD enhancement for perfect jewelry placement
"""

import os
import sys
import cv2
import numpy as np
from typing import Dict, List, Tuple
import json
import time

# Import our modules
from jewelry_tryon_clean import CleanJewelryTryOnSystem
from jewelry_sd_enhancer import JewelrySDEnhancer

class JewelrySDPipeline:
    """
    Complete pipeline: Clean jewelry placement + SD enhancement
    """
    
    def __init__(self, sd_api_url: str = "http://10.100.20.76:7860"):
        self.clean_system = CleanJewelryTryOnSystem()
        self.sd_enhancer = JewelrySDEnhancer(sd_api_url)
        self.supported_jewelry_types = self.clean_system.supported_jewelry_types
    
    def process_with_sd_enhancement(self, 
                                  image_path: str,
                                  jewelry_configs: List[Dict],
                                  output_dir: str = "sd_enhanced_jewelry",
                                  enhancement_strength: float = 0.7,
                                  upscale_factor: float = 1.0) -> List[Dict]:
        """
        Complete pipeline: Clean jewelry placement + SD enhancement
        
        Args:
            image_path: Path to input image
            jewelry_configs: List of jewelry configurations
            output_dir: Output directory for results
            enhancement_strength: SD enhancement strength (0.0-1.0)
            upscale_factor: Upscaling factor for final output
        
        Returns:
            List of processing results
        """
        try:
            print(f"\n=== COMPLETE JEWELRY SD PIPELINE ===")
            print(f"Processing {len(jewelry_configs)} jewelry types with SD enhancement")
            print(f"Input image: {image_path}")
            print(f"SD API: {self.sd_enhancer.sd_api_url}")
            
            # Create output directories
            clean_dir = os.path.join(output_dir, "clean_placement")
            sd_dir = os.path.join(output_dir, "sd_enhanced")
            os.makedirs(clean_dir, exist_ok=True)
            os.makedirs(sd_dir, exist_ok=True)
            
            results = []
            
            # Step 1: Clean jewelry placement
            print(f"\n--- STEP 1: CLEAN JEWELRY PLACEMENT ---")
            clean_results = self.clean_system.batch_process_jewelry(
                image_path, jewelry_configs, clean_dir
            )
            
            if not clean_results:
                print("❌ Clean jewelry placement failed")
                return []
            
            print(f"✅ Clean placement completed: {len(clean_results)} jewelry types")
            
            # Step 2: Prepare SD enhancement configs
            print(f"\n--- STEP 2: PREPARING SD ENHANCEMENT ---")
            sd_configs = []
            for i, config in enumerate(jewelry_configs):
                jewelry_type = config['jewelry_type']
                base_name = os.path.splitext(os.path.basename(image_path))[0]
                clean_image_path = os.path.join(clean_dir, f"{base_name}_{jewelry_type}_clean.jpg")
                
                if os.path.exists(clean_image_path):
                    sd_configs.append({
                        'jewelry_type': jewelry_type,
                        'jewelry_image_path': clean_image_path
                    })
                    print(f"  ✅ {jewelry_type} ready for SD enhancement")
                else:
                    print(f"  ⚠️ {jewelry_type} clean image not found")
            
            if not sd_configs:
                print("❌ No clean images available for SD enhancement")
                return []
            
            # Step 3: SD enhancement
            print(f"\n--- STEP 3: SD ENHANCEMENT ---")
            sd_results = self.sd_enhancer.batch_enhance_jewelry(
                image_path, sd_configs, sd_dir, enhancement_strength
            )
            
            if not sd_results:
                print("❌ SD enhancement failed")
                return []
            
            print(f"✅ SD enhancement completed: {len(sd_results)} jewelry types")
            
            # Step 4: Upscaling (if requested)
            if upscale_factor > 1.0:
                print(f"\n--- STEP 4: UPSCALING (x{upscale_factor}) ---")
                for result in sd_results:
                    enhanced_path = result['enhanced_image_path']
                    enhanced_image = cv2.imread(enhanced_path)
                    
                    if enhanced_image is not None:
                        upscaled_image = self.sd_enhancer.upscale_enhanced_image(
                            enhanced_image, upscale_factor
                        )
                        
                        if upscaled_image is not None:
                            # Save upscaled image
                            upscaled_path = enhanced_path.replace('.jpg', f'_upscaled_{upscale_factor}x.jpg')
                            cv2.imwrite(upscaled_path, upscaled_image)
                            result['upscaled_image_path'] = upscaled_path
                            print(f"  ✅ {result['jewelry_type']} upscaled: {upscaled_path}")
            
            # Step 5: Compile results
            print(f"\n--- STEP 5: COMPILING RESULTS ---")
            for i, sd_result in enumerate(sd_results):
                jewelry_type = sd_result['jewelry_type']
                
                # Find corresponding clean result
                clean_result = None
                for clean_res in clean_results:
                    if clean_res.get('jewelry_type') == jewelry_type:
                        clean_result = clean_res
                        break
                
                # Compile complete result
                complete_result = {
                    'jewelry_type': jewelry_type,
                    'clean_image_path': sd_result['enhanced_image_path'].replace('sd_enhanced', 'clean_placement'),
                    'sd_enhanced_path': sd_result['enhanced_image_path'],
                    'enhancement_info': sd_result['enhancement_info'],
                    'upscaled_path': sd_result.get('upscaled_image_path', ''),
                    'processing_time': time.time(),
                    'pipeline_version': '1.0'
                }
                
                if clean_result:
                    complete_result['clean_placement_info'] = clean_result
                
                results.append(complete_result)
                print(f"  ✅ {jewelry_type} pipeline completed")
            
            # Step 6: Save pipeline summary
            summary_path = os.path.join(output_dir, "pipeline_summary.json")
            pipeline_summary = {
                'input_image': image_path,
                'jewelry_configs': jewelry_configs,
                'enhancement_strength': enhancement_strength,
                'upscale_factor': upscale_factor,
                'results': results,
                'processing_time': time.time(),
                'pipeline_version': '1.0'
            }
            
            with open(summary_path, 'w') as f:
                json.dump(pipeline_summary, f, indent=2)
            
            print(f"\n=== PIPELINE COMPLETE ===")
            print(f"Successfully processed: {len(results)}/{len(jewelry_configs)} jewelry types")
            print(f"Results saved in: {output_dir}")
            print(f"Pipeline summary: {summary_path}")
            
            return results
            
        except Exception as e:
            print(f"❌ Error in SD pipeline: {str(e)}")
            return []
    
    def process_single_jewelry_with_sd(self, 
                                     image_path: str,
                                     jewelry_path: str,
                                     jewelry_type: str,
                                     output_path: str = None,
                                     enhancement_strength: float = 0.7) -> Tuple[np.ndarray, Dict]:
        """
        Process single jewelry type with SD enhancement
        
        Args:
            image_path: Path to input image
            jewelry_path: Path to jewelry image
            jewelry_type: Type of jewelry
            output_path: Output path for result
            enhancement_strength: SD enhancement strength
        
        Returns:
            Tuple of (enhanced_image, processing_info)
        """
        try:
            print(f"\n=== SINGLE JEWELRY SD PROCESSING ===")
            print(f"Processing {jewelry_type} with SD enhancement")
            
            # Step 1: Clean jewelry placement
            print("Step 1: Clean jewelry placement...")
            clean_image, clean_info = self.clean_system.process_image_with_jewelry(
                image_path, jewelry_path, jewelry_type, remove_background=True
            )
            
            if clean_image is None:
                raise Exception("Clean jewelry placement failed")
            
            # Step 2: SD enhancement
            print("Step 2: SD enhancement...")
            original_image = cv2.imread(image_path)
            enhanced_image, enhancement_info = self.sd_enhancer.enhance_jewelry_placement(
                original_image, clean_image, jewelry_type, 
                strength=enhancement_strength
            )
            
            if enhanced_image is None:
                raise Exception("SD enhancement failed")
            
            # Step 3: Save result
            if output_path:
                cv2.imwrite(output_path, enhanced_image)
                print(f"Result saved to: {output_path}")
            
            # Compile processing info
            processing_info = {
                'jewelry_type': jewelry_type,
                'clean_placement_info': clean_info,
                'enhancement_info': enhancement_info,
                'enhancement_strength': enhancement_strength,
                'processing_time': time.time()
            }
            
            print(f"✅ Single jewelry SD processing completed!")
            return enhanced_image, processing_info
            
        except Exception as e:
            print(f"❌ Error in single jewelry SD processing: {str(e)}")
            return None, {}
    
    def show_pipeline_info(self):
        """Display pipeline information and capabilities"""
        print("\n=== JEWELRY SD PIPELINE INFO ===")
        print("This pipeline combines clean jewelry placement with SD enhancement")
        print(f"SD API URL: {self.sd_enhancer.sd_api_url}")
        print("\nSupported jewelry types:")
        for jewelry_type in self.supported_jewelry_types:
            print(f"  - {jewelry_type}")
        print("\nPipeline steps:")
        print("  1. Clean jewelry placement (jewelry_tryon_clean.py)")
        print("  2. SD enhancement for perfect positioning")
        print("  3. Optional upscaling")
        print("  4. Result compilation and saving")
        print("\nFeatures:")
        print("  - Professional clean output")
        print("  - AI-enhanced jewelry positioning")
        print("  - Batch processing support")
        print("  - Upscaling capabilities")
        print("  - Comprehensive error handling")
        print("=" * 50)

def main():
    """
    Main function for command line usage
    """
    if len(sys.argv) < 4:
        print("=== JEWELRY SD PIPELINE ===")
        print("Usage: python jewelry_sd_pipeline.py <image_path> <jewelry_path> <jewelry_type> [output_path] [enhancement_strength]")
        print("\nExample:")
        print("  python jewelry_sd_pipeline.py face.jpg earring.jpg earring result.jpg 0.7")
        print("  python jewelry_sd_pipeline.py face.jpg ring.jpg ring result.jpg 0.8")
        print("\nParameters:")
        print("  enhancement_strength: 0.0-1.0 (default: 0.7)")
        print("    - 0.5 = subtle enhancement")
        print("    - 0.7 = balanced enhancement")
        print("    - 0.9 = strong enhancement")
        print("\nThis pipeline uses Stable Diffusion to perfect jewelry placement!")
        print("Make sure your SD API is running at http://10.100.20.76:7860")
        return
    
    image_path = sys.argv[1]
    jewelry_path = sys.argv[2]
    jewelry_type = sys.argv[3]
    output_path = sys.argv[4] if len(sys.argv) > 4 else None
    enhancement_strength = float(sys.argv[5]) if len(sys.argv) > 5 else 0.7
    
    # Validate inputs
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        return
    
    if not os.path.exists(jewelry_path):
        print(f"Error: Jewelry file not found: {jewelry_path}")
        return
    
    # Initialize pipeline
    pipeline = JewelrySDPipeline("http://10.100.20.76:7860")
    
    # Process single jewelry with SD enhancement
    result_image, processing_info = pipeline.process_single_jewelry_with_sd(
        image_path, jewelry_path, jewelry_type, output_path, enhancement_strength
    )
    
    if result_image is not None:
        print(f"\n🎉 Jewelry SD pipeline completed successfully!")
        if output_path:
            print(f"📁 Result saved to: {output_path}")
        print(f"🔧 Enhancement strength: {enhancement_strength}")
    else:
        print(f"\n❌ Jewelry SD pipeline failed!")

if __name__ == "__main__":
    main()
