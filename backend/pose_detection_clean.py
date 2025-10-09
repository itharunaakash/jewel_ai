import mediapipe as mp
import cv2
import os
import sys
from PIL import Image
import numpy as np

# Initialize MediaPipe solutions
mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic

# Try to import rembg, if not available, provide fallback
try:
    from rembg import remove
    REMBG_AVAILABLE = True
except ImportError:
    REMBG_AVAILABLE = False
    print("Warning: rembg not available. Background removal will be disabled.")

def process_image_clean(image_path):
    """
    Process a single image for pose detection using MediaPipe holistic model
    Returns the original image and MediaPipe results (no visualization)
    """
    try:
        # Check if image file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Read the image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from: {image_path}")
        
        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Initialize holistic model
        with mp_holistic.Holistic(static_image_mode=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            # Process the image
            results = holistic.process(rgb_image)
            
            # Return original image (no landmarks drawn) and results
            return image, results
            
    except Exception as e:
        print(f"Error processing image: {str(e)}")
        return None, None

def main():
    """
    Main function to process images for pose detection (clean version)
    """
    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python pose_detection_clean.py <image_path> [output_path]")
        print("Example: python pose_detection_clean.py input.jpg output_clean.jpg")
        print("This version returns clean images without any landmark visualization")
        return
    
    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "clean_" + os.path.basename(input_path)
    
    print(f"Processing image: {input_path}")
    
    # Process the image (clean version)
    clean_image, results = process_image_clean(input_path)
    
    if clean_image is not None:
        # Save the clean image
        cv2.imwrite(output_path, clean_image)
        print(f"Clean image saved to: {output_path}")
        print("Image processing completed successfully!")
        
        # Print landmark information (without visualization)
        if results.face_landmarks:
            print(f"Face landmarks detected: {len(results.face_landmarks.landmark)} points")
        if results.pose_landmarks:
            print(f"Pose landmarks detected: {len(results.pose_landmarks.landmark)} points")
        if results.left_hand_landmarks:
            print(f"Left hand landmarks detected: {len(results.left_hand_landmarks.landmark)} points")
        if results.right_hand_landmarks:
            print(f"Right hand landmarks detected: {len(results.right_hand_landmarks.landmark)} points")
    else:
        print("Failed to process image")

if __name__ == "__main__":
    main()
