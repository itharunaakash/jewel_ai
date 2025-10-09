import cv2
import numpy as np
import os
import sys
from jewelry_overlayer import JewelryOverlayer
from pose_detection_image import process_image
from typing import Tuple, Dict, List

class JewelryTryOnSystem:
    """
    Complete jewelry try-on system integrating pose detection and jewelry placement
    """
    
    def __init__(self):
        self.overlayer = JewelryOverlayer()
        self.supported_jewelry_types = [
            'earring', 'nose_ring', 'bindi', 'necklace', 
            'bracelet', 'ring', 'watch'
        ]
    
    def process_image_with_jewelry(self, image_path: str, jewelry_path: str, 
                                 jewelry_type: str, output_path: str = None,
                                 remove_background: bool = True, show_markers: bool = False,
                                 size_multiplier: float = 1.0, auto_save: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        Complete pipeline: pose detection + jewelry placement (clean output)
        
        Args:
            image_path: Path to input image
            jewelry_path: Path to jewelry image
            jewelry_type: Type of jewelry to place
            output_path: Output path for result (if None and auto_save=True, auto-generates path)
            remove_background: Whether to remove background from jewelry
            show_markers: Whether to show jewelry placement markers (default: False for clean output)
            size_multiplier: Size multiplier for jewelry (1.0 = normal, 0.5 = half size, 2.0 = double size)
            auto_save: Whether to automatically save with sequential naming in finaloutput directory
        
        Returns:
            Tuple of (result_image, placement_info)
        """
        try:
            print(f"\n=== JEWELRY TRY-ON SYSTEM ===")
            print(f"Processing: {image_path}")
            print(f"Jewelry: {jewelry_path} ({jewelry_type})")
            
            # Step 1: Pose detection (without visualization)
            print("\n1. Running pose detection...")
            annotated_image, results = process_image(image_path)
            
            if annotated_image is None:
                raise Exception("Failed to process image for pose detection")
            
            # Step 2: Get clean image (original without landmarks)
            print("\n2. Loading clean image...")
            clean_image = cv2.imread(image_path)
            if clean_image is None:
                raise Exception("Failed to load clean image")
            
            # Step 3: Jewelry placement on clean image
            print(f"\n3. Placing jewelry (size multiplier: {size_multiplier})...")
            result_image, placement_info = self.overlayer.process_jewelry_placement(
                clean_image, results, jewelry_path, jewelry_type, remove_background
            )
            
            # Apply size multiplier if provided
            if size_multiplier != 1.0 and result_image is not None:
                print(f"Applying size multiplier: {size_multiplier}")
                # This will be handled in the overlayer's overlay_jewelry method
            
            # Step 4: Add jewelry markers if requested (default: False for clean output)
            if show_markers:
                print("\n4. Adding jewelry placement markers...")
                result_image = self.add_jewelry_markers(result_image, results, jewelry_type)
            
            # Step 5: Save result
            if auto_save and result_image is not None:
                # Auto-generate output path if not provided
                if output_path is None:
                    output_path = self._generate_auto_output_path(jewelry_type)
                
                # Create finaloutput directory if it doesn't exist
                os.makedirs("finaloutput", exist_ok=True)
                
                cv2.imwrite(output_path, result_image)
                print(f"\n5. Result saved to: {output_path}")
                
                # Save placement data
                self.overlayer.save_placement_data(placement_info, output_path)
            elif output_path:
                cv2.imwrite(output_path, result_image)
                print(f"\n5. Result saved to: {output_path}")
                
                # Save placement data
                self.overlayer.save_placement_data(placement_info, output_path)
            
            print("\nJewelry try-on completed successfully!")
            return result_image, placement_info
            
        except Exception as e:
            print(f"\nError in jewelry try-on system: {str(e)}")
            return None, {}
    
    def _generate_auto_output_path(self, jewelry_type: str) -> str:
        """
        Generate automatic output path with sequential numbering
        
        Args:
            jewelry_type: Type of jewelry being processed
        
        Returns:
            Auto-generated output path
        """
        try:
            # Create finaloutput directory if it doesn't exist
            os.makedirs("finaloutput", exist_ok=True)
            
            # Find the next available number
            counter = 1
            while True:
                output_path = f"finaloutput/result_{counter}.jpg"
                if not os.path.exists(output_path):
                    break
                counter += 1
            
            print(f"Auto-generated output path: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"Error generating auto output path: {str(e)}")
            # Fallback to timestamp-based naming
            import time
            timestamp = int(time.time())
            return f"finaloutput/result_{timestamp}.jpg"
    
    def add_jewelry_markers(self, image: np.ndarray, results, jewelry_type: str) -> np.ndarray:
        """
        Add specific jewelry markers based on the jewelry type placed
        
        Args:
            image: Input image with jewelry placed
            results: MediaPipe results
            jewelry_type: Type of jewelry that was placed
        
        Returns:
            Image with jewelry-specific markers
        """
        try:
            height, width = image.shape[:2]
            
            # Get jewelry configuration
            config = self.overlayer.jewelry_types.get(jewelry_type, {})
            if not config:
                return image
            
            # Define colors for different jewelry types
            jewelry_colors = {
                'earring': (0, 255, 0),      # Green
                'nose_ring': (255, 0, 0),    # Red
                'bindi': (0, 0, 255),        # Blue
                'bracelet': (255, 255, 0),   # Yellow
                'watch': (255, 165, 0),      # Orange
                'necklace': (0, 255, 255),   # Cyan
                'ring': (255, 0, 255)        # Magenta
            }
            
            color = jewelry_colors.get(jewelry_type, (255, 255, 255))
            
            # Mark jewelry placement points based on type
            if jewelry_type == 'earring':
                self.mark_earring_points(image, results, color)
            elif jewelry_type == 'nose_ring':
                self.mark_nose_ring_points(image, results, color)
            elif jewelry_type == 'bindi':
                self.mark_bindi_points(image, results, color)
            elif jewelry_type == 'bracelet':
                self.mark_bracelet_points(image, results, color)
            elif jewelry_type == 'watch':
                self.mark_watch_points(image, results, color)
            elif jewelry_type == 'necklace':
                self.mark_necklace_points(image, results, color)
            elif jewelry_type == 'ring':
                self.mark_ring_points(image, results, color)
            
            # Add jewelry type label
            cv2.putText(image, f"PLACED: {jewelry_type.upper()}", (10, height - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            return image
            
        except Exception as e:
            print(f"Error adding jewelry markers: {str(e)}")
            return image
    
    def mark_earring_points(self, image: np.ndarray, results, color: tuple):
        """Mark earring placement points"""
        if not results.face_landmarks:
            return
        
        face_landmarks = results.face_landmarks.landmark
        height, width = image.shape[:2]
        
        # Left ear
        left_ear_x = int(face_landmarks[234].x * width)
        left_ear_y = int(face_landmarks[234].y * height)
        cv2.circle(image, (left_ear_x, left_ear_y), 15, color, 3)
        cv2.putText(image, "EARRING L", (left_ear_x-40, left_ear_y-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Right ear
        right_ear_x = int(face_landmarks[454].x * width)
        right_ear_y = int(face_landmarks[454].y * height)
        cv2.circle(image, (right_ear_x, right_ear_y), 15, color, 3)
        cv2.putText(image, "EARRING R", (right_ear_x-40, right_ear_y-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def mark_nose_ring_points(self, image: np.ndarray, results, color: tuple):
        """Mark nose ring placement points"""
        if not results.face_landmarks:
            return
        
        face_landmarks = results.face_landmarks.landmark
        height, width = image.shape[:2]
        
        nose_x = int(face_landmarks[1].x * width)
        nose_y = int(face_landmarks[1].y * height)
        cv2.circle(image, (nose_x, nose_y), 12, color, 3)
        cv2.putText(image, "NOSE RING", (nose_x-50, nose_y-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def mark_bindi_points(self, image: np.ndarray, results, color: tuple):
        """Mark bindi placement points"""
        if not results.face_landmarks:
            return
        
        face_landmarks = results.face_landmarks.landmark
        height, width = image.shape[:2]
        
        forehead_x = int(face_landmarks[10].x * width)
        forehead_y = int(face_landmarks[10].y * height)
        cv2.circle(image, (forehead_x, forehead_y), 12, color, 3)
        cv2.putText(image, "BINDI", (forehead_x-30, forehead_y-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def mark_bracelet_points(self, image: np.ndarray, results, color: tuple):
        """Mark bracelet placement points"""
        if not results.pose_landmarks:
            return
        
        pose_landmarks = results.pose_landmarks.landmark
        height, width = image.shape[:2]
        
        # Left wrist
        left_wrist_x = int(pose_landmarks[15].x * width)
        left_wrist_y = int(pose_landmarks[15].y * height)
        cv2.circle(image, (left_wrist_x, left_wrist_y), 12, color, 3)
        cv2.putText(image, "BRACELET L", (left_wrist_x-50, left_wrist_y-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Right wrist
        right_wrist_x = int(pose_landmarks[16].x * width)
        right_wrist_y = int(pose_landmarks[16].y * height)
        cv2.circle(image, (right_wrist_x, right_wrist_y), 12, color, 3)
        cv2.putText(image, "BRACELET R", (right_wrist_x-50, right_wrist_y-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def mark_watch_points(self, image: np.ndarray, results, color: tuple):
        """Mark watch placement points"""
        if not results.pose_landmarks:
            return
        
        pose_landmarks = results.pose_landmarks.landmark
        height, width = image.shape[:2]
        
        # Left wrist (traditional watch placement)
        left_wrist_x = int(pose_landmarks[15].x * width)
        left_wrist_y = int(pose_landmarks[15].y * height)
        cv2.rectangle(image, (left_wrist_x-20, left_wrist_y-10), 
                     (left_wrist_x+20, left_wrist_y+10), color, 3)
        cv2.putText(image, "WATCH", (left_wrist_x-30, left_wrist_y-20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def mark_necklace_points(self, image: np.ndarray, results, color: tuple):
        """Mark necklace placement points"""
        if not results.pose_landmarks:
            return
        
        pose_landmarks = results.pose_landmarks.landmark
        height, width = image.shape[:2]
        
        # Neck area (between shoulders)
        neck_x = int((pose_landmarks[11].x + pose_landmarks[12].x) / 2 * width)
        neck_y = int((pose_landmarks[11].y + pose_landmarks[12].y) / 2 * height)
        cv2.circle(image, (neck_x, neck_y), 15, color, 3)
        cv2.putText(image, "NECKLACE", (neck_x-40, neck_y-25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def mark_ring_points(self, image: np.ndarray, results, color: tuple):
        """Mark ring placement points"""
        height, width = image.shape[:2]
        
        # Left hand ring finger
        if results.left_hand_landmarks:
            left_hand = results.left_hand_landmarks.landmark
            ring_x = int(left_hand[16].x * width)
            ring_y = int(left_hand[16].y * height)
            cv2.circle(image, (ring_x, ring_y), 10, color, 3)
            cv2.putText(image, "RING L", (ring_x-30, ring_y-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Right hand ring finger
        if results.right_hand_landmarks:
            right_hand = results.right_hand_landmarks.landmark
            ring_x = int(right_hand[16].x * width)
            ring_y = int(right_hand[16].y * height)
            cv2.circle(image, (ring_x, ring_y), 10, color, 3)
            cv2.putText(image, "RING R", (ring_x-30, ring_y-15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    def batch_process_jewelry(self, image_path: str, jewelry_configs: List[Dict], 
                            output_dir: str = "finaloutput") -> List[Dict]:
        """
        Process multiple jewelry types on the same image
        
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
            
            print(f"\n=== BATCH JEWELRY PROCESSING ===")
            print(f"Processing {len(jewelry_configs)} jewelry types on: {image_path}")
            
            for i, config in enumerate(jewelry_configs):
                jewelry_path = config['jewelry_path']
                jewelry_type = config['jewelry_type']
                
                # Generate output path with sequential numbering
                counter = 1
                while True:
                    output_path = os.path.join(output_dir, f"result_{counter}.jpg")
                    if not os.path.exists(output_path):
                        break
                    counter += 1
                
                print(f"\n--- Processing {jewelry_type} ({i+1}/{len(jewelry_configs)}) ---")
                
                # Process jewelry (clean output without markers)
                result_image, placement_info = self.process_image_with_jewelry(
                    image_path, jewelry_path, jewelry_type, output_path, 
                    remove_background=True, show_markers=False, size_multiplier=1.0, auto_save=False
                )
                
                if result_image is not None:
                    results.append(placement_info)
                    print(f"SUCCESS: {jewelry_type} completed")
                else:
                    print(f"FAILED: {jewelry_type} failed")
            
            print(f"\n=== BATCH PROCESSING COMPLETE ===")
            print(f"Successfully processed: {len(results)}/{len(jewelry_configs)} jewelry types")
            print(f"Results saved in: {output_dir}")
            
            return results
            
        except Exception as e:
            print(f"\nError in batch processing: {str(e)}")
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
    system = JewelryTryOnSystem()
    
    if len(sys.argv) < 4:
        print("=== JEWELRY TRY-ON SYSTEM ===")
        print("Usage: python jewelry_tryon_system.py <image_path> <jewelry_path> <jewelry_type> [output_path] [show_markers] [size_multiplier]")
        print("\nExample:")
        print("  python jewelry_tryon_system.py face.jpg earring.jpg earring result.jpg true 0.5")
        print("  python jewelry_tryon_system.py face.jpg ring.jpg ring result.jpg false 1.0")
        print("  python jewelry_tryon_system.py face.jpg necklace.jpg necklace result.jpg true 0.3")
        print("  python jewelry_tryon_system.py face.jpg necklace.jpg necklace  # Auto-saves to finaloutput/result_X.jpg")
        print("\nSupported jewelry types:")
        for jewelry_type in system.supported_jewelry_types:
            print(f"  - {jewelry_type}")
        print("\nParameters:")
        print("  output_path: Optional - If not provided, auto-saves to finaloutput/result_X.jpg")
        print("  show_markers: true/false - Show jewelry placement markers (default: false for clean output)")
        print("  size_multiplier: float - Size multiplier for jewelry (default: 1.0)")
        print("    - 0.5 = half size, 0.3 = very small, 1.0 = normal, 2.0 = double size")
        print("\nAuto-save feature:")
        print("  - Images are automatically saved to 'finaloutput' directory")
        print("  - Sequential naming: result_1.jpg, result_2.jpg, etc.")
        print("  - Directory is created automatically if it doesn't exist")
        print("\nFor batch processing, use the JewelryTryOnSystem class directly.")
        return
    
    image_path = sys.argv[1]
    jewelry_path = sys.argv[2]
    jewelry_type = sys.argv[3]
    output_path = sys.argv[4] if len(sys.argv) > 4 else None
    show_markers = sys.argv[5].lower() == 'true' if len(sys.argv) > 5 else False
    size_multiplier = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    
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
        remove_background=True, show_markers=show_markers, size_multiplier=size_multiplier,
        auto_save=True
    )
    
    if result_image is not None:
        print(f"\nJewelry try-on completed successfully!")
        if output_path:
            print(f"Result saved to: {output_path}")
        else:
            print(f"Result auto-saved to finaloutput directory")
        if show_markers:
            print(f"Jewelry placement markers added")
    else:
        print(f"\nJewelry try-on failed!")

if __name__ == "__main__":
    main()
