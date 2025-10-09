"""
Jewelry Result to SD Pipeline
Processes generated jewelry try-on results from finaloutput directory and enhances them with Stable Diffusion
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
from jewelry_sd_enhancer import JewelrySDEnhancer

class JewelryResultSDPipeline:
    """
    Pipeline to process jewelry try-on results and enhance them with SD
    """
    
    def __init__(self, sd_api_url: str = "http://10.100.20.76:7860"):
        self.sd_enhancer = JewelrySDEnhancer(sd_api_url)
        self.supported_jewelry_types = [
            'earring', 'nose_ring', 'bindi', 'necklace', 
            'bracelet', 'ring', 'watch'
        ]
    
    def process_result_with_sd(self, 
                             result_image_path: str,
                             original_image_path: str,
                             jewelry_type: str,
                             output_path: str = None,
                             enhancement_strength: float = 0.7,
                             upscale_factor: float = 1.0) -> Tuple[np.ndarray, Dict]:
        """
        Process a single jewelry try-on result with SD enhancement
        
        Args:
            result_image_path: Path to the generated jewelry try-on result
            original_image_path: Path to the original input image
            jewelry_type: Type of jewelry
            output_path: Output path for enhanced result
            enhancement_strength: SD enhancement strength (0.0-1.0)
            upscale_factor: Upscaling factor for final output
        
        Returns:
            Tuple of (enhanced_image, processing_info)
        """
        try:
            print(f"\n=== PROCESSING RESULT WITH SD ===")
            print(f"Result image: {result_image_path}")
            print(f"Original image: {original_image_path}")
            print(f"Jewelry type: {jewelry_type}")
            print(f"Enhancement strength: {enhancement_strength}")
            
            # Load images
            result_image = cv2.imread(result_image_path)
            original_image = cv2.imread(original_image_path)
            
            if result_image is None:
                raise Exception(f"Failed to load result image: {result_image_path}")
            
            if original_image is None:
                raise Exception(f"Failed to load original image: {original_image_path}")
            
            # Step 1: SD enhancement
            print("Step 1: SD enhancement...")
            enhanced_image, enhancement_info = self.sd_enhancer.enhance_jewelry_placement(
                original_image, result_image, jewelry_type, 
                strength=enhancement_strength
            )
            
            if enhanced_image is None:
                raise Exception("SD enhancement failed")
            
            # Step 2: Upscaling (if requested)
            if upscale_factor > 1.0:
                print(f"Step 2: Upscaling (x{upscale_factor})...")
                upscaled_image = self.sd_enhancer.upscale_enhanced_image(
                    enhanced_image, upscale_factor
                )
                
                if upscaled_image is not None:
                    enhanced_image = upscaled_image
                    print(f"Upscaling completed")
            
            # Step 3: Save result
            if output_path:
                cv2.imwrite(output_path, enhanced_image)
                print(f"Enhanced result saved to: {output_path}")
            
            # Compile processing info
            processing_info = {
                'jewelry_type': jewelry_type,
                'result_image_path': result_image_path,
                'original_image_path': original_image_path,
                'enhancement_info': enhancement_info,
                'enhancement_strength': enhancement_strength,
                'upscale_factor': upscale_factor,
                'processing_time': time.time(),
                'pipeline_version': '1.0'
            }
            
            print(f"SUCCESS: Result SD processing completed!")
            return enhanced_image, processing_info
            
        except Exception as e:
            print(f"Error in result SD processing: {str(e)}")
            return None, {}
    
    def batch_process_results(self, 
                            finaloutput_dir: str = "finaloutput",
                            original_image_path: str = None,
                            output_dir: str = "sd_enhanced_results",
                            enhancement_strength: float = 0.7,
                            upscale_factor: float = 1.0) -> List[Dict]:
        """
        Process all jewelry try-on results in finaloutput directory with SD enhancement
        
        Args:
            finaloutput_dir: Directory containing jewelry try-on results
            original_image_path: Path to original input image (if None, will try to detect)
            output_dir: Output directory for enhanced results
            enhancement_strength: SD enhancement strength (0.0-1.0)
            upscale_factor: Upscaling factor for final output
        
        Returns:
            List of processing results
        """
        try:
            print(f"\n=== BATCH PROCESSING RESULTS WITH SD ===")
            print(f"Processing results from: {finaloutput_dir}")
            print(f"Output directory: {output_dir}")
            print(f"Enhancement strength: {enhancement_strength}")
            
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
                output_path = os.path.join(output_dir, f"{base_name}_sd_enhanced.jpg")
                
                # Try to detect jewelry type from placement data
                jewelry_type = self._detect_jewelry_type(result_file)
                
                # Process with SD
                enhanced_image, processing_info = self.process_result_with_sd(
                    result_file, original_image_path, jewelry_type, 
                    output_path, enhancement_strength, upscale_factor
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
                'upscale_factor': upscale_factor,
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
    
    def show_pipeline_info(self):
        """Display pipeline information and capabilities"""
        print("\n=== JEWELRY RESULT SD PIPELINE INFO ===")
        print("This pipeline processes jewelry try-on results and enhances them with SD")
        print(f"SD API URL: {self.sd_enhancer.sd_api_url}")
        print("\nSupported jewelry types:")
        for jewelry_type in self.supported_jewelry_types:
            print(f"  - {jewelry_type}")
        print("\nPipeline steps:")
        print("  1. Load jewelry try-on result from finaloutput directory")
        print("  2. Load original input image")
        print("  3. SD enhancement for perfect positioning")
        print("  4. Optional upscaling")
        print("  5. Save enhanced result")
        print("\nFeatures:")
        print("  - Batch processing of all results")
        print("  - Automatic jewelry type detection")
        print("  - Original image detection")
        print("  - AI-enhanced positioning")
        print("  - Upscaling capabilities")
        print("  - Comprehensive error handling")
        print("=" * 50)

def main():
    """
    Main function for command line usage
    """
    if len(sys.argv) < 2:
        print("=== JEWELRY RESULT SD PIPELINE ===")
        print("Usage:")
        print("  Single result: python jewelry_result_sd_pipeline.py <result_image> <original_image> <jewelry_type> [output_path] [enhancement_strength]")
        print("  Batch process: python jewelry_result_sd_pipeline.py --batch [finaloutput_dir] [original_image] [output_dir] [enhancement_strength]")
        print("\nExamples:")
        print("  python jewelry_result_sd_pipeline.py finaloutput/result_1.jpg images/face.png necklace enhanced_result.jpg 0.7")
        print("  python jewelry_result_sd_pipeline.py --batch finaloutput images/face.png sd_enhanced 0.8")
        print("\nParameters:")
        print("  enhancement_strength: 0.0-1.0 (default: 0.7)")
        print("    - 0.5 = subtle enhancement")
        print("    - 0.7 = balanced enhancement")
        print("    - 0.9 = strong enhancement")
        print("\nThis pipeline enhances jewelry try-on results with Stable Diffusion!")
        print("Make sure your SD API is running at http://10.100.20.76:7860")
        return
    
    # Initialize pipeline
    pipeline = JewelryResultSDPipeline("http://10.100.20.76:7860")
    
    if sys.argv[1] == "--batch":
        # Batch processing mode
        finaloutput_dir = sys.argv[2] if len(sys.argv) > 2 else "finaloutput"
        original_image = sys.argv[3] if len(sys.argv) > 3 else None
        output_dir = sys.argv[4] if len(sys.argv) > 4 else "sd_enhanced_results"
        enhancement_strength = float(sys.argv[5]) if len(sys.argv) > 5 else 0.7
        
        # Validate inputs
        if not os.path.exists(finaloutput_dir):
            print(f"Error: Finaloutput directory not found: {finaloutput_dir}")
            return
        
        if original_image and not os.path.exists(original_image):
            print(f"Error: Original image not found: {original_image}")
            return
        
        # Process batch
        results = pipeline.batch_process_results(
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
            print("Usage: python jewelry_result_sd_pipeline.py <result_image> <original_image> <jewelry_type> [output_path] [enhancement_strength]")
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
        enhanced_image, processing_info = pipeline.process_result_with_sd(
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
