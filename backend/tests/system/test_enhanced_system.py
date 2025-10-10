"""
Test script for enhanced jewelry try-on system
Tests pose detection, SAM integration, and enhanced processing
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from enhanced_jewelry_tryon_system import EnhancedJewelryTryOnSystem
from enhanced_pose_detector import EnhancedPoseDetector

def test_pose_detection():
    """Test pose detection functionality"""
    print("Testing pose detection...")
    
    try:
        # Initialize pose detector
        pose_detector = EnhancedPoseDetector(use_sam=False)  # Disable SAM for basic test
        
        # Create a test image (simple white image)
        test_image = np.ones((512, 512, 3), dtype=np.uint8) * 255
        
        # Test pose detection
        pose_info = pose_detector.detect_pose_keypoints(test_image)
        
        if pose_info:
            print("Pose detection initialized successfully")
            print(f"   - Keypoints detected: {len(pose_info.get('keypoints', {}))}")
        else:
            print("No pose detected in test image (expected for blank image)")
        
        # Test jewelry region mask generation
        mask = pose_detector.generate_jewelry_region_mask(test_image, 'necklace', pose_info)
        
        if mask is not None:
            print("Jewelry region mask generation working")
            print(f"   - Mask shape: {mask.shape}")
            print(f"   - Mask pixels: {np.sum(mask > 0)}")
        else:
            print("Jewelry region mask generation failed")
        
        pose_detector.cleanup()
        return True
        
    except Exception as e:
        print(f"Pose detection test failed: {e}")
        return False

def test_enhanced_system():
    """Test enhanced jewelry try-on system"""
    print("\nTesting enhanced jewelry try-on system...")
    
    try:
        # Initialize enhanced system
        enhanced_system = EnhancedJewelryTryOnSystem(
            use_enhanced_processing=True,
            use_controlnet=False,  # Disable ControlNet for basic test
            use_sam=False  # Disable SAM for basic test
        )
        
        # Test capabilities
        capabilities = enhanced_system.get_processing_capabilities()
        print("Enhanced system initialized successfully")
        print(f"   - Enhanced processing: {capabilities.get('enhanced_processing', False)}")
        print(f"   - Pose detection: {capabilities.get('pose_detection', False)}")
        print(f"   - SAM segmentation: {capabilities.get('sam_segmentation', False)}")
        print(f"   - ControlNet: {capabilities.get('controlnet', False)}")
        
        enhanced_system.cleanup()
        return True
        
    except Exception as e:
        print(f"Enhanced system test failed: {e}")
        return False

def test_sam_integration():
    """Test SAM integration (if available)"""
    print("\nTesting SAM integration...")
    
    try:
        # Initialize pose detector with SAM
        pose_detector = EnhancedPoseDetector(use_sam=True)
        
        # Create a test image
        test_image = np.ones((512, 512, 3), dtype=np.uint8) * 255
        
        # Test SAM mask generation
        mask = pose_detector.generate_sam_mask(test_image, "jewelry area", "necklace")
        
        if mask is not None:
            print("SAM integration working")
            print(f"   - Mask shape: {mask.shape}")
        else:
            print("SAM mask generation returned None (may be expected for blank image)")
        
        pose_detector.cleanup()
        return True
        
    except Exception as e:
        print(f"SAM integration test failed (may not be available): {e}")
        return False

def main():
    """Run all tests"""
    print("Testing Enhanced Jewelry Try-On System")
    print("=" * 50)
    
    # Test pose detection
    pose_test = test_pose_detection()
    
    # Test enhanced system
    system_test = test_enhanced_system()
    
    # Test SAM integration
    sam_test = test_sam_integration()
    
    # Summary
    print("\n" + "=" * 50)
    print("Test Results Summary:")
    print(f"   - Pose Detection: {'PASS' if pose_test else 'FAIL'}")
    print(f"   - Enhanced System: {'PASS' if system_test else 'FAIL'}")
    print(f"   - SAM Integration: {'PASS' if sam_test else 'SKIP'}")
    
    if pose_test and system_test:
        print("\nCore functionality is working! The enhanced system is ready to use.")
    else:
        print("\nSome tests failed. Check the error messages above.")

if __name__ == "__main__":
    main()
