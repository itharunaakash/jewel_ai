"""
Jewelry Inpaint Processor
Enhanced processor that includes inpainting for better SD results
"""

import os
import sys
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import time
import glob

# Import our modules
from jewelry_inpainting import JewelryInpainting
from jewelry_result_processor import JewelryResultProcessor

class JewelryInpaintProcessor:
    """
    Enhanced processor with inpainting capabilities
    """
    
    def __init__(self, use_sd: bool = True, sd_api_url: str = "http://10.100.20.76:7860"):
        self.use_sd = use_sd
        self.sd_api_url = sd_api_url
        self.inpainter = None
        self.basic_processor = None
        
        if use_sd:
            try:
                self.inpainter = JewelryInpainting(sd_api_url)
                print(f"SD inpainting enabled with API: {sd_api_url}")
            except Exception as e:
                print(f"Warning: SD inpainting not available: {str(e)}")
                print("Falling back to basic enhancement")
                self.use_sd = False
        
        # Always initialize basic processor as fallback
        self.basic_processor = JewelryResultProcessor(use_sd=False)
    
    def process_result_with_inpainting(self, 
                                     result_image_path: str,
                                     original_image_path: str,
                                     jewelry_type: str,
                                     placement_info: Dict,
                                     output_path: str = None,
                                     enhancement_strength: float = 0.7,
                                     custom_prompt: str = None) -> Tuple[np.ndarray, Dict]:
        """
        Process jewelry try-on result with inpainting enhancement
        
        Args:
            result_image_path: Path to the generated jewelry try-on result
            original_image_path: Path to the original input image
            jewelry_type: Type of jewelry
            placement_info: Jewelry placement information
            output_path: Output path for enhanced result
            enhancement_strength: Enhancement strength (0.0-1.0)
            custom_prompt: Custom inpainting prompt
        
        Returns:
            Tuple of (enhanced_image, processing_info)
        """
        try:
            print(f"\n=== PROCESSING RESULT WITH INPAINTING ===")
            print(f"Result image: {result_image_path}")
            print(f"Original image: {original_image_path}")
            print(f"Jewelry type: {jewelry_type}")
            print(f"Enhancement strength: {enhancement_strength}")
            print(f"SD inpainting: {'Enabled' if self.use_sd else 'Disabled'}")
            
            # Load images
            result_image = cv2.imread(result_image_path)
            original_image = cv2.imread(original_image_path)
            
            if result_image is None:
                raise Exception(f"Failed to load result image: {result_image_path}")
            
            if original_image is None:
                raise Exception(f"Failed to load original image: {original_image_path}")
            
            # Step 1: Inpainting enhancement (if SD is available)
            if self.use_sd and self.inpainter:
                print("Step 1: Enhanced SD inpainting with paper's techniques...")
                
                # Try enhanced inpainting first
                inpainted_image, inpainting_info = self.inpainter.process_jewelry_inpainting(
                    result_image, original_image, jewelry_type, custom_prompt
                )
                
                if inpainted_image is not None:
                    enhanced_image = inpainted_image
                    enhancement_type = "Enhanced_SD_Inpainting"
                    enhancement_info = inpainting_info
                    print("Enhanced SD inpainting completed successfully")
                else:
                    print("Enhanced inpainting failed, trying legacy method")
                    inpainted_image, inpainting_info = self.inpainter.process_jewelry_inpainting_legacy(
                        result_image, placement_info, jewelry_type, custom_prompt
                    )
                    
                    if inpainted_image is not None:
                        enhanced_image = inpainted_image
                        enhancement_type = "Legacy_SD_Inpainting"
                        enhancement_info = inpainting_info
                        print("Legacy SD inpainting completed successfully")
                    else:
                        print("All SD inpainting failed, falling back to basic enhancement")
                        enhanced_image = self.basic_processor.basic_enhance_image(result_image, "sharpen")
                        enhancement_type = "Basic_Fallback"
                        enhancement_info = {
                            'type': 'basic_sharpen_fallback',
                            'reason': 'All SD inpainting methods failed'
                        }
            else:
                print("Step 1: Basic enhancement...")
                enhanced_image = self.basic_processor.basic_enhance_image(result_image, "sharpen")
                enhancement_type = "Basic"
                enhancement_info = {
                    'type': 'basic_sharpen',
                    'strength': enhancement_strength,
                    'method': 'OpenCV filter2D'
                }
            
            if enhanced_image is None:
                raise Exception("Enhancement failed")
            
            print(f"Enhancement completed using {enhancement_type} method")
            
            # Step 2: Save result
            if output_path:
                cv2.imwrite(output_path, enhanced_image)
                print(f"Enhanced result saved to: {output_path}")
            
            # Compile processing info
            processing_info = {
                'jewelry_type': jewelry_type,
                'result_image_path': result_image_path,
                'original_image_path': original_image_path,
                'enhancement_type': enhancement_type,
                'enhancement_info': enhancement_info,
                'enhancement_strength': enhancement_strength,
                'placement_info': placement_info,
                'processing_time': time.time(),
                'pipeline_version': '2.0'
            }
            
            print(f"SUCCESS: Result processing with inpainting completed!")
            return enhanced_image, processing_info
            
        except Exception as e:
            print(f"Error in result processing with inpainting: {str(e)}")
            return None, {}
    
    def batch_process_results_with_inpainting(self, 
                                            finaloutput_dir: str = "finaloutput",
                                            original_image_path: str = None,
                                            output_dir: str = "inpaint_enhanced_results",
                                            enhancement_strength: float = 0.7,
                                            custom_prompt: str = None) -> List[Dict]:
        """
        Process all jewelry try-on results with inpainting enhancement
        
        Args:
            finaloutput_dir: Directory containing jewelry try-on results
            original_image_path: Path to original input image
            output_dir: Output directory for enhanced results
            enhancement_strength: Enhancement strength (0.0-1.0)
            custom_prompt: Custom inpainting prompt
        
        Returns:
            List of processing results
        """
        try:
            print(f"\n=== BATCH PROCESSING RESULTS WITH INPAINTING ===")
            print(f"Processing results from: {finaloutput_dir}")
            print(f"Output directory: {output_dir}")
            print(f"Enhancement strength: {enhancement_strength}")
            print(f"SD inpainting: {'Enabled' if self.use_sd else 'Disabled'}")
            
            # Create output directory
            os.makedirs(output_dir, exist_ok=True)
            
            # Find all result images
            result_pattern = os.path.join(finaloutput_dir, "result_*.jpg")
            result_files = glob.glob(result_pattern)
            
            if not result_files:
                print(f"No result files found in {finaloutput_dir}")
                return []
            
            print(f"Found {len(result_files)} result files to process")
            
            # Try to detect original image if not provided
            if original_image_path is None:
                original_image_path = self._detect_original_image(finaloutput_dir)
                if original_image_path is None:
                    print("Warning: Could not detect original image, using first result as reference")
                    original_image_path = result_files[0]
            
            results = []
            
            # Process each result file
            for i, result_file in enumerate(result_files):
                print(f"\n--- Processing {i+1}/{len(result_files)}: {os.path.basename(result_file)} ---")
                
                # Generate output path
                base_name = os.path.splitext(os.path.basename(result_file))[0]
                enhancement_suffix = "inpaint_enhanced" if self.use_sd else "enhanced"
                output_path = os.path.join(output_dir, f"{base_name}_{enhancement_suffix}.jpg")
                
                # Try to detect jewelry type and placement info
                jewelry_type = self._detect_jewelry_type(result_file)
                placement_info = self._load_placement_info(result_file)
                
                # Process with inpainting enhancement
                enhanced_image, processing_info = self.process_result_with_inpainting(
                    result_file, original_image_path, jewelry_type, placement_info,
                    output_path, enhancement_strength, custom_prompt
                )
                
                if enhanced_image is not None:
                    results.append(processing_info)
                    print(f"SUCCESS: {os.path.basename(result_file)} enhanced with inpainting")
                else:
                    print(f"FAILED: {os.path.basename(result_file)} enhancement failed")
            
            # Save batch processing summary
            summary_path = os.path.join(output_dir, "inpaint_batch_processing_summary.json")
            batch_summary = {
                'finaloutput_dir': finaloutput_dir,
                'original_image_path': original_image_path,
                'enhancement_strength': enhancement_strength,
                'custom_prompt': custom_prompt,
                'use_sd': self.use_sd,
                'total_processed': len(results),
                'total_files': len(result_files),
                'results': results,
                'processing_time': time.time(),
                'pipeline_version': '2.0'
            }
            
            with open(summary_path, 'w') as f:
                json.dump(batch_summary, f, indent=2)
            
            print(f"\n=== BATCH PROCESSING COMPLETE ===")
            print(f"Successfully processed: {len(results)}/{len(result_files)} results")
            print(f"Inpaint enhanced results saved in: {output_dir}")
            print(f"Batch summary: {summary_path}")
            
            return results
            
        except Exception as e:
            print(f"Error in batch processing with inpainting: {str(e)}")
            return []
    
    def _detect_original_image(self, finaloutput_dir: str) -> Optional[str]:
        """Try to detect the original input image from placement data"""
        try:
            # Look for placement data files
            placement_pattern = os.path.join(finaloutput_dir, "result_*_placement.json")
            placement_files = glob.glob(placement_pattern)
            
            if placement_files:
                # Read first placement file to get original image path
                with open(placement_files[0], 'r') as f:
                    placement_data = json.load(f)
                
                # Try to extract original image path from placement data
                if 'original_image_path' in placement_data:
                    return placement_data['original_image_path']
                
                # Look for common original image locations
                common_paths = [
                    "images/user/face.png",
                    "images/user/face.jpg",
                    "input.jpg",
                    "input.png"
                ]
                
                for path in common_paths:
                    if os.path.exists(path):
                        return path
            
            return None
            
        except Exception as e:
            print(f"Error detecting original image: {str(e)}")
            return None
    
    def _detect_jewelry_type(self, result_file: str) -> str:
        """Try to detect jewelry type from placement data"""
        try:
            # Look for corresponding placement data file
            base_name = os.path.splitext(result_file)[0]
            placement_file = f"{base_name}_placement.json"
            
            if os.path.exists(placement_file):
                with open(placement_file, 'r') as f:
                    placement_data = json.load(f)
                
                if 'jewelry_type' in placement_data:
                    return placement_data['jewelry_type']
            
            # Default to 'necklace' if detection fails
            return 'necklace'
            
        except Exception as e:
            print(f"Error detecting jewelry type: {str(e)}")
            return 'necklace'
    
    def _load_placement_info(self, result_file: str) -> Dict:
        """Load placement information from JSON file"""
        try:
            # Look for corresponding placement data file
            base_name = os.path.splitext(result_file)[0]
            placement_file = f"{base_name}_placement.json"
            
            if os.path.exists(placement_file):
                with open(placement_file, 'r') as f:
                    return json.load(f)
            
            return {}
            
        except Exception as e:
            print(f"Error loading placement info: {str(e)}")
            return {}
    
    def show_processor_info(self):
        """Display processor information and capabilities"""
        print("\n=== JEWELRY INPAINT PROCESSOR INFO ===")
        print("This processor enhances jewelry try-on results with inpainting")
        print(f"SD inpainting: {'Enabled' if self.use_sd else 'Disabled'}")
        if self.use_sd:
            print(f"SD API URL: {self.sd_api_url}")
        print("\nEnhancement methods:")
        if self.use_sd:
            print("  - Stable Diffusion inpainting (primary)")
            print("  - Basic OpenCV enhancement (fallback)")
        else:
            print("  - Basic OpenCV enhancement (sharpen, contrast, brightness)")
        print("\nPipeline steps:")
        print("  1. Load jewelry try-on result from finaloutput directory")
        print("  2. Load original input image and placement info")
        print("  3. Create inpainting mask for jewelry region")
        print("  4. Apply SD inpainting for seamless integration")
        print("  5. Save enhanced result")
        print("\nFeatures:")
        print("  - Advanced inpainting for jewelry regions")
        print("  - Mask-based enhancement")
        print("  - Seamless jewelry integration")
        print("  - Batch processing support")
        print("  - Fallback to basic enhancement")
        print("  - Comprehensive error handling")
        print("=" * 50)

def main():
    """
    Main function for command line usage
    """
    if len(sys.argv) < 2:
        print("=== JEWELRY INPAINT PROCESSOR ===")
        print("Usage:")
        print("  Single result: python jewelry_inpaint_processor.py <result_image> <original_image> <jewelry_type> [output_path] [enhancement_strength]")
        print("  Batch process: python jewelry_inpaint_processor.py --batch [finaloutput_dir] [original_image] [output_dir] [enhancement_strength]")
        print("  With SD: python jewelry_inpaint_processor.py --batch --sd [finaloutput_dir] [original_image] [output_dir] [enhancement_strength]")
        print("\nExamples:")
        print("  python jewelry_inpaint_processor.py finaloutput/result_1.jpg images/user/face.png necklace enhanced_result.jpg 0.7")
        print("  python jewelry_inpaint_processor.py --batch finaloutput images/user/face.png inpaint_enhanced 0.8")
        print("  python jewelry_inpaint_processor.py --batch --sd finaloutput images/user/face.png sd_inpaint_enhanced 0.7")
        print("\nParameters:")
        print("  enhancement_strength: 0.0-1.0 (default: 0.7)")
        print("    - 0.5 = subtle enhancement")
        print("    - 0.7 = balanced enhancement")
        print("    - 0.9 = strong enhancement")
        print("\nThis processor enhances jewelry try-on results with inpainting!")
        return
    
    # Parse arguments
    use_sd = "--sd" in sys.argv
    if use_sd:
        sys.argv.remove("--sd")
    
    # Initialize processor
    processor = JewelryInpaintProcessor(use_sd=use_sd)
    
    if sys.argv[1] == "--batch":
        # Batch processing mode
        finaloutput_dir = sys.argv[2] if len(sys.argv) > 2 else "finaloutput"
        original_image = sys.argv[3] if len(sys.argv) > 3 else None
        output_dir = sys.argv[4] if len(sys.argv) > 4 else "inpaint_enhanced_results"
        enhancement_strength = float(sys.argv[5]) if len(sys.argv) > 5 else 0.7
        
        # Validate inputs
        if not os.path.exists(finaloutput_dir):
            print(f"Error: Finaloutput directory not found: {finaloutput_dir}")
            return
        
        if original_image and not os.path.exists(original_image):
            print(f"Error: Original image not found: {original_image}")
            return
        
        # Process batch
        results = processor.batch_process_results_with_inpainting(
            finaloutput_dir, original_image, output_dir, enhancement_strength
        )
        
        if results:
            print(f"\nSUCCESS: Batch processing completed! {len(results)} results enhanced with inpainting")
        else:
            print(f"\nFAILED: Batch processing failed!")
    
    else:
        # Single result processing mode
        if len(sys.argv) < 4:
            print("Error: Not enough arguments for single result processing")
            print("Usage: python jewelry_inpaint_processor.py <result_image> <original_image> <jewelry_type> [output_path] [enhancement_strength]")
            return
        
        result_image = sys.argv[1]
        original_image = sys.argv[2]
        jewelry_type = sys.argv[3]
        output_path = sys.argv[4] if len(sys.argv) > 4 else None
        enhancement_strength = float(sys.argv[5]) if len(sys.argv) > 5 else 0.7
        
        # Validate inputs
        if not os.path.exists(result_image):
            print(f"Error: Result image not found: {result_image}")
            return
        
        if not os.path.exists(original_image):
            print(f"Error: Original image not found: {original_image}")
            return
        
        # Process single result
        enhanced_image, processing_info = processor.process_result_with_inpainting(
            result_image, original_image, jewelry_type, {}, output_path, enhancement_strength
        )
        
        if enhanced_image is not None:
            print(f"\nSUCCESS: Single result processing completed!")
            if output_path:
                print(f"Enhanced result saved to: {output_path}")
        else:
            print(f"\nFAILED: Single result processing failed!")

if __name__ == "__main__":
    main()
