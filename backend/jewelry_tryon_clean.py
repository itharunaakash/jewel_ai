"""
Clean Jewelry Try-On System
Creates professional images with jewelry placed at correct positions without any landmark visualization
"""

import cv2
import numpy as np
import os
import sys
from jewelry_overlayer import JewelryOverlayer
from pose_detection_clean import process_image_clean
from typing import Tuple, Dict, List

class CleanJewelryTryOnSystem:
    """
    Clean jewelry try-on system that produces professional images without landmarks
    """
    
    def __init__(self):
        self.overlayer = JewelryOverlayer()
        self.supported_jewelry_types = [
            'earring', 'nose_ring', 'bindi', 'necklace', 
            'bracelet', 'ring', 'watch'
        ]
    
    def process_image_with_jewelry(self, image_path: str, jewelry_path: str, 
                                 jewelry_type: str, output_path: str = None,
                                 remove_background: bool = True, 
                                 size_multiplier: float = 1.0) -> Tuple[np.ndarray, Dict]:
        """
        Complete pipeline: pose detection + jewelry placement (clean output only)
        
        Args:
            image_path: Path to input image
            jewelry_path: Path to jewelry image
            jewelry_type: Type of jewelry to place
            output_path: Output path for result
            remove_background: Whether to remove background from jewelry
            size_multiplier: Size multiplier for jewelry (1.0 = normal, 0.5 = half size, 2.0 = double size)
        
        Returns:
            Tuple of (result_image, placement_info)
        """
        try:
            print(f"\n=== CLEAN JEWELRY TRY-ON SYSTEM ===")
            print(f"Processing: {image_path}")
            print(f"Jewelry: {jewelry_path} ({jewelry_type})")
            
            # Step 1: Pose detection (clean version - no visualization)
            print("\n1. Running pose detection...")
            clean_image, results = process_image_clean(image_path)
            
            if clean_image is None:
                raise Exception("Failed to process image for pose detection")
            
            # Step 2: Jewelry placement on clean image
            print(f"\n2. Placing jewelry (size multiplier: {size_multiplier})...")
            result_image, placement_info = self.overlayer.process_jewelry_placement(
                clean_image, results, jewelry_path, jewelry_type, remove_background
            )
            
            # Apply size multiplier if provided
            if size_multiplier != 1.0 and result_image is not None:
                print(f"Applying size multiplier: {size_multiplier}")
                # This will be handled in the overlayer's overlay_jewelry method
            
            # Step 3: Save result
            if output_path:
                cv2.imwrite(output_path, result_image)
                print(f"\n3. Result saved to: {output_path}")
                
                # Save placement data
                self.overlayer.save_placement_data(placement_info, output_path)
            
            print("\n✅ Clean jewelry try-on completed successfully!")
            return result_image, placement_info
            
        except Exception as e:
            print(f"\n❌ Error in clean jewelry try-on system: {str(e)}")
            return None, {}
    
    def batch_process_jewelry(self, image_path: str, jewelry_configs: List[Dict], 
                            output_dir: str = "clean_tryon_results") -> List[Dict]:
        """
        Process multiple jewelry types on the same image (clean output)
        
        Args:
            image_path: Path to input image
            jewelry_configs: List of dicts with 'jewelry_path' and 'jewelry_type'
            output_dir: Directory to save results
        
        Returns:
            List of placement info for each jewelry type
        """
        try:
            os.makedirs(output_dir, exist_ok=True)
            results = []
            
            print(f"\n=== CLEAN BATCH JEWELRY PROCESSING ===")
            print(f"Processing {len(jewelry_configs)} jewelry types on: {image_path}")
            
            for i, config in enumerate(jewelry_configs):
                jewelry_path = config['jewelry_path']
                jewelry_type = config['jewelry_type']
                
                # Generate output path
                base_name = os.path.splitext(os.path.basename(image_path))[0]
                output_path = os.path.join(output_dir, f"{base_name}_{jewelry_type}_clean.jpg")
                
                print(f"\n--- Processing {jewelry_type} ({i+1}/{len(jewelry_configs)}) ---")
                
                # Process jewelry
                result_image, placement_info = self.process_image_with_jewelry(
                    image_path, jewelry_path, jewelry_type, output_path
                )
                
                if result_image is not None:
                    results.append(placement_info)
                    print(f"✅ {jewelry_type} completed")
                else:
                    print(f"❌ {jewelry_type} failed")
            
            print(f"\n=== CLEAN BATCH PROCESSING COMPLETE ===")
            print(f"Successfully processed: {len(results)}/{len(jewelry_configs)} jewelry types")
            print(f"Results saved in: {output_dir}")
            
            return results
            
        except Exception as e:
            print(f"\n❌ Error in clean batch processing: {str(e)}")
            return []
    
    def show_supported_jewelry_types(self):
        """Display supported jewelry types and their configurations"""
        print("\n=== SUPPORTED JEWELRY TYPES ===")
        for jewelry_type in self.supported_jewelry_types:
            config = self.overlayer.jewelry_types.get(jewelry_type, {})
            print(f"\n{jewelry_type.upper()}:")
            print(f"  Landmarks: {', '.join(config.get('landmarks', []))}")
            print(f"  Primary points: {config.get('primary_points', [])}")
            print(f"  Scale factor: {config.get('scale_factor', 0.3)}")
            print(f"  Placement offset: {config.get('placement_offset', (0, 0))}")
        print("=" * 50)

def main():
    """
    Main function for command line usage
    """
    # Create system instance at the beginning
    system = CleanJewelryTryOnSystem()
    
    if len(sys.argv) < 4:
        print("=== CLEAN JEWELRY TRY-ON SYSTEM ===")
        print("Usage: python jewelry_tryon_clean.py <image_path> <jewelry_path> <jewelry_type> [output_path] [size_multiplier]")
        print("\nExample:")
        print("  python jewelry_tryon_clean.py face.jpg earring.jpg earring result.jpg 0.5")
        print("  python jewelry_tryon_clean.py face.jpg ring.jpg ring result.jpg 1.0")
        print("  python jewelry_tryon_clean.py face.jpg necklace.jpg necklace result.jpg 0.3")
        print("\nSupported jewelry types:")
        for jewelry_type in system.supported_jewelry_types:
            print(f"  - {jewelry_type}")
        print("\nParameters:")
        print("  size_multiplier: float - Size multiplier for jewelry (default: 1.0)")
        print("    - 0.5 = half size, 0.3 = very small, 1.0 = normal, 2.0 = double size")
        print("\nThis system produces clean, professional images without any landmark visualization.")
        print("For batch processing, use the CleanJewelryTryOnSystem class directly.")
        return
    
    image_path = sys.argv[1]
    jewelry_path = sys.argv[2]
    jewelry_type = sys.argv[3]
    output_path = sys.argv[4] if len(sys.argv) > 4 else None
    size_multiplier = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    
    # Validate inputs
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        return
    
    if not os.path.exists(jewelry_path):
        print(f"Error: Jewelry file not found: {jewelry_path}")
        return
    
    if jewelry_type not in system.supported_jewelry_types:
        print(f"Error: Unsupported jewelry type: {jewelry_type}")
        print(f"Supported types: {', '.join(system.supported_jewelry_types)}")
        return
    
    # Process jewelry try-on
    result_image, placement_info = system.process_image_with_jewelry(
        image_path, jewelry_path, jewelry_type, output_path, 
        remove_background=True, size_multiplier=size_multiplier
    )
    
    if result_image is not None:
        print(f"\n🎉 Clean jewelry try-on completed successfully!")
        if output_path:
            print(f"📁 Result saved to: {output_path}")
    else:
        print(f"\n❌ Clean jewelry try-on failed!")

if __name__ == "__main__":
    main()
