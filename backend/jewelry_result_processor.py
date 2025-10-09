"""
Jewelry Result Processor
Processes generated jewelry try-on results from finaloutput directory with optional enhancement
Works with or without Stable Diffusion API
"""

import os
import sys
import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import time
import glob

class JewelryResultProcessor:
    """
    Processor for jewelry try-on results with optional enhancement
    """
    
    def __init__(self, use_sd: bool = False, sd_api_url: str = "http://10.100.20.76:7860"):
        self.use_sd = use_sd
        self.sd_api_url = sd_api_url
        self.sd_enhancer = None
        
        if use_sd:
            try:
                from jewelry_sd_enhancer import JewelrySDEnhancer
                self.sd_enhancer = JewelrySDEnhancer(sd_api_url)
                print(f"SD enhancement enabled with API: {sd_api_url}")
            except Exception as e:
                print(f"Warning: SD enhancement not available: {str(e)}")
                print("Falling back to basic enhancement")
                self.use_sd = False
    
    def basic_enhance_image(self, image: np.ndarray, enhancement_type: str = "sharpen") -> np.ndarray:
        """
        Apply basic image enhancement without SD
        
        Args:
            image: Input image
            enhancement_type: Type of enhancement ('sharpen', 'contrast', 'brightness')
        
        Returns:
            Enhanced image
        """
        try:
            if enhancement_type == "sharpen":
                # Sharpening kernel
                kernel = np.array([[-1,-1,-1],
                                 [-1, 9,-1],
                                 [-1,-1,-1]])
                enhanced = cv2.filter2D(image, -1, kernel)
                enhanced = np.clip(enhanced, 0, 255).astype(np.uint8)
                
            elif enhancement_type == "contrast":
                # Increase contrast
                alpha = 1.2  # Contrast control
                beta = 10    # Brightness control
                enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
                
            elif enhancement_type == "brightness":
                # Increase brightness
                alpha = 1.1  # Contrast control
                beta = 20    # Brightness control
                enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
                
            else:
                enhanced = image
            
            return enhanced
            
        except Exception as e:
            print(f"Error in basic enhancement: {str(e)}")
            return image
    
    def process_result(self, 
                      result_image_path: str,
                      original_image_path: str,
                      jewelry_type: str,
                      output_path: str = None,
                      enhancement_strength: float = 0.7) -> Tuple[np.ndarray, Dict]:
        """
        Process a single jewelry try-on result with enhancement
        
        Args:
            result_image_path: Path to the generated jewelry try-on result
            original_image_path: Path to the original input image
            jewelry_type: Type of jewelry
            output_path: Output path for enhanced result
            enhancement_strength: Enhancement strength (0.0-1.0)
        
        Returns:
            Tuple of (enhanced_image, processing_info)
        """
        try:
            print(f"\n=== PROCESSING RESULT ===")
            print(f"Result image: {result_image_path}")
            print(f"Original image: {original_image_path}")
            print(f"Jewelry type: {jewelry_type}")
            print(f"Enhancement strength: {enhancement_strength}")
            print(f"SD enhancement: {'Enabled' if self.use_sd else 'Disabled'}")
            
            # Load images
            result_image = cv2.imread(result_image_path)
            original_image = cv2.imread(original_image_path)
            
            if result_image is None:
                raise Exception(f"Failed to load result image: {result_image_path}")
            
            if original_image is None:
                raise Exception(f"Failed to load original image: {original_image_path}")
            
            # Step 1: Enhancement
            print("Step 1: Image enhancement...")
            if self.use_sd and self.sd_enhancer:
                # Use SD enhancement
                enhanced_image, enhancement_info = self.sd_enhancer.enhance_jewelry_placement(
                    original_image, result_image, jewelry_type, 
                    strength=enhancement_strength
                )
                enhancement_type = "SD"
            else:
                # Use basic enhancement
                enhanced_image = self.basic_enhance_image(result_image, "sharpen")
                enhancement_info = {
                    'type': 'basic_sharpen',
                    'strength': enhancement_strength,
                    'method': 'OpenCV filter2D'
                }
                enhancement_type = "Basic"
            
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
                'processing_time': time.time(),
                'pipeline_version': '1.0'
            }
            
            print(f"SUCCESS: Result processing completed!")
            return enhanced_image, processing_info
            
        except Exception as e:
            print(f"Error in result processing: {str(e)}")
            return None, {}
    
    def batch_process_results(self, 
                            finaloutput_dir: str = "finaloutput",
                            original_image_path: str = None,
                            output_dir: str = "enhanced_results",
                            enhancement_strength: float = 0.7) -> List[Dict]:
        """
        Process all jewelry try-on results in finaloutput directory with enhancement
        
        Args:
            finaloutput_dir: Directory containing jewelry try-on results
            original_image_path: Path to original input image (if None, will try to detect)
            output_dir: Output directory for enhanced results
            enhancement_strength: Enhancement strength (0.0-1.0)
        
        Returns:
            List of processing results
        """
        try:
            print(f"\n=== BATCH PROCESSING RESULTS ===")
            print(f"Processing results from: {finaloutput_dir}")
            print(f"Output directory: {output_dir}")
            print(f"Enhancement strength: {enhancement_strength}")
            print(f"SD enhancement: {'Enabled' if self.use_sd else 'Disabled'}")
            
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
                enhancement_suffix = "sd_enhanced" if self.use_sd else "enhanced"
                output_path = os.path.join(output_dir, f"{base_name}_{enhancement_suffix}.jpg")
                
                # Try to detect jewelry type from placement data
                jewelry_type = self._detect_jewelry_type(result_file)
                
                # Process with enhancement
                enhanced_image, processing_info = self.process_result(
                    result_file, original_image_path, jewelry_type, 
                    output_path, enhancement_strength
                )
                
                if enhanced_image is not None:
                    results.append(processing_info)
                    print(f"SUCCESS: {os.path.basename(result_file)} enhanced")
                else:
                    print(f"FAILED: {os.path.basename(result_file)} enhancement failed")
            
            # Save batch processing summary
            summary_path = os.path.join(output_dir, "batch_processing_summary.json")
            batch_summary = {
                'finaloutput_dir': finaloutput_dir,
                'original_image_path': original_image_path,
                'enhancement_strength': enhancement_strength,
                'use_sd': self.use_sd,
                'total_processed': len(results),
                'total_files': len(result_files),
                'results': results,
                'processing_time': time.time(),
                'pipeline_version': '1.0'
            }
            
            with open(summary_path, 'w') as f:
                json.dump(batch_summary, f, indent=2)
            
            print(f"\n=== BATCH PROCESSING COMPLETE ===")
            print(f"Successfully processed: {len(results)}/{len(result_files)} results")
            print(f"Enhanced results saved in: {output_dir}")
            print(f"Batch summary: {summary_path}")
            
            return results
            
        except Exception as e:
            print(f"Error in batch processing: {str(e)}")
            return []
    
    def _detect_original_image(self, finaloutput_dir: str) -> Optional[str]:
        """
        Try to detect the original input image from placement data
        
        Args:
            finaloutput_dir: Directory containing results
        
        Returns:
            Path to original image if found, None otherwise
        """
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
                    "images/face.png",
                    "images/face.jpg",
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
        """
        Try to detect jewelry type from placement data
        
        Args:
            result_file: Path to result image file
        
        Returns:
            Detected jewelry type or 'unknown'
        """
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
    
    def show_processor_info(self):
        """Display processor information and capabilities"""
        print("\n=== JEWELRY RESULT PROCESSOR INFO ===")
        print("This processor enhances jewelry try-on results with optional SD integration")
        print(f"SD enhancement: {'Enabled' if self.use_sd else 'Disabled'}")
        if self.use_sd:
            print(f"SD API URL: {self.sd_api_url}")
        print("\nEnhancement methods:")
        if self.use_sd:
            print("  - Stable Diffusion AI enhancement (primary)")
            print("  - Basic OpenCV enhancement (fallback)")
        else:
            print("  - Basic OpenCV enhancement (sharpen, contrast, brightness)")
        print("\nPipeline steps:")
        print("  1. Load jewelry try-on result from finaloutput directory")
        print("  2. Load original input image")
        print("  3. Apply enhancement (SD or basic)")
        print("  4. Save enhanced result")
        print("\nFeatures:")
        print("  - Batch processing of all results")
        print("  - Automatic jewelry type detection")
        print("  - Original image detection")
        print("  - Multiple enhancement methods")
        print("  - Comprehensive error handling")
        print("=" * 50)

def main():
    """
    Main function for command line usage
    """
    if len(sys.argv) < 2:
        print("=== JEWELRY RESULT PROCESSOR ===")
        print("Usage:")
        print("  Single result: python jewelry_result_processor.py <result_image> <original_image> <jewelry_type> [output_path] [enhancement_strength]")
        print("  Batch process: python jewelry_result_processor.py --batch [finaloutput_dir] [original_image] [output_dir] [enhancement_strength]")
        print("  With SD: python jewelry_result_processor.py --batch --sd [finaloutput_dir] [original_image] [output_dir] [enhancement_strength]")
        print("\nExamples:")
        print("  python jewelry_result_processor.py finaloutput/result_1.jpg images/face.png necklace enhanced_result.jpg 0.7")
        print("  python jewelry_result_processor.py --batch finaloutput images/face.png enhanced 0.8")
        print("  python jewelry_result_processor.py --batch --sd finaloutput images/face.png sd_enhanced 0.7")
        print("\nParameters:")
        print("  enhancement_strength: 0.0-1.0 (default: 0.7)")
        print("    - 0.5 = subtle enhancement")
        print("    - 0.7 = balanced enhancement")
        print("    - 0.9 = strong enhancement")
        print("\nThis processor enhances jewelry try-on results!")
        return
    
    # Parse arguments
    use_sd = "--sd" in sys.argv
    if use_sd:
        sys.argv.remove("--sd")
    
    # Initialize processor
    processor = JewelryResultProcessor(use_sd=use_sd)
    
    if sys.argv[1] == "--batch":
        # Batch processing mode
        finaloutput_dir = sys.argv[2] if len(sys.argv) > 2 else "finaloutput"
        original_image = sys.argv[3] if len(sys.argv) > 3 else None
        output_dir = sys.argv[4] if len(sys.argv) > 4 else "enhanced_results"
        enhancement_strength = float(sys.argv[5]) if len(sys.argv) > 5 else 0.7
        
        # Validate inputs
        if not os.path.exists(finaloutput_dir):
            print(f"Error: Finaloutput directory not found: {finaloutput_dir}")
            return
        
        if original_image and not os.path.exists(original_image):
            print(f"Error: Original image not found: {original_image}")
            return
        
        # Process batch
        results = processor.batch_process_results(
            finaloutput_dir, original_image, output_dir, enhancement_strength
        )
        
        if results:
            print(f"\nSUCCESS: Batch processing completed! {len(results)} results enhanced")
        else:
            print(f"\nFAILED: Batch processing failed!")
    
    else:
        # Single result processing mode
        if len(sys.argv) < 4:
            print("Error: Not enough arguments for single result processing")
            print("Usage: python jewelry_result_processor.py <result_image> <original_image> <jewelry_type> [output_path] [enhancement_strength]")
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
        enhanced_image, processing_info = processor.process_result(
            result_image, original_image, jewelry_type, output_path, enhancement_strength
        )
        
        if enhanced_image is not None:
            print(f"\nSUCCESS: Single result processing completed!")
            if output_path:
                print(f"Enhanced result saved to: {output_path}")
        else:
            print(f"\nFAILED: Single result processing failed!")

if __name__ == "__main__":
    main()
