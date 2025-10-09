"""
Simple script to process all jewelry try-on results from finaloutput directory to SD enhancement
"""

import os
import sys
from jewelry_result_sd_pipeline import JewelryResultSDPipeline

def main():
    """
    Main function to process all results from finaloutput directory
    """
    print("=== PROCESSING JEWELRY RESULTS TO SD ===")
    
    # Check if finaloutput directory exists
    finaloutput_dir = "finaloutput"
    if not os.path.exists(finaloutput_dir):
        print(f"Error: {finaloutput_dir} directory not found!")
        print("Please run jewelry_tryon_system.py first to generate results.")
        return
    
    # Check if there are any result files
    import glob
    result_files = glob.glob(os.path.join(finaloutput_dir, "result_*.jpg"))
    if not result_files:
        print(f"Error: No result files found in {finaloutput_dir}!")
        print("Please run jewelry_tryon_system.py first to generate results.")
        return
    
    print(f"Found {len(result_files)} result files to process")
    
    # Initialize SD pipeline
    pipeline = JewelryResultSDPipeline("http://10.100.20.76:7860")
    
    # Process all results
    print("\nStarting SD enhancement process...")
    results = pipeline.batch_process_results(
        finaloutput_dir=finaloutput_dir,
        original_image_path="images/face.png",  # Default original image
        output_dir="sd_enhanced_results",
        enhancement_strength=0.7,
        upscale_factor=1.0
    )
    
    if results:
        print(f"\nSUCCESS: All results processed with SD enhancement!")
        print(f"Enhanced results saved in: sd_enhanced_results/")
        print(f"Total processed: {len(results)} results")
    else:
        print(f"\nFAILED: SD enhancement failed!")
        print("Please check if the SD API is running at http://10.100.20.76:7860")

if __name__ == "__main__":
    main()
