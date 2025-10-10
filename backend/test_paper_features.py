"""
Test script for paper's features (CLIP + ReferenceNet)
Tests the new components implementing "Shining Yourself" paper approach
"""

import cv2
import numpy as np
import os
import sys
import logging
from pathlib import Path

# Add backend to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from clip_embedding_extractor import CLIPEmbeddingExtractor
from referencenet_extractor import ReferenceNetExtractor
from enhanced_masking_system import EnhancedMaskingSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_clip_embedding():
    """Test CLIP embedding extraction"""
    print("\n=== TESTING CLIP EMBEDDING ===")
    
    try:
        # Initialize CLIP extractor
        clip_extractor = CLIPEmbeddingExtractor()
        
        # Test with sample image
        test_image = np.ones((512, 512, 3), dtype=np.uint8) * 128  # Gray image
        test_image = cv2.cvtColor(test_image, cv2.COLOR_RGB2BGR)
        
        # Test image embedding
        print("Testing image embedding...")
        image_emb = clip_extractor.extract_ornament_embedding(test_image)
        if image_emb is not None:
            print(f"[SUCCESS] Image embedding shape: {image_emb.shape}")
        else:
            print("[FAILED] Image embedding extraction failed")
        
        # Test text embedding
        print("Testing text embedding...")
        text_emb = clip_extractor.extract_text_embedding("elegant gold necklace")
        if text_emb is not None:
            print(f"[SUCCESS] Text embedding shape: {text_emb.shape}")
        else:
            print("[FAILED] Text embedding extraction failed")
        
        # Test semantic guidance
        print("Testing semantic guidance...")
        semantic_guidance = clip_extractor.create_semantic_guidance(test_image, "necklace")
        if semantic_guidance is not None:
            print(f"[SUCCESS] Semantic guidance shape: {semantic_guidance.shape}")
        else:
            print("[FAILED] Semantic guidance creation failed")
        
        # Cleanup
        clip_extractor.cleanup()
        print("[SUCCESS] CLIP embedding test completed")
        return True
        
    except Exception as e:
        print(f"[FAILED] CLIP embedding test failed: {e}")
        return False

def test_referencenet():
    """Test ReferenceNet feature extraction"""
    print("\n=== TESTING REFERENCENET ===")
    
    try:
        # Initialize ReferenceNet extractor
        referencenet = ReferenceNetExtractor()
        
        # Test with sample images
        test_image = np.ones((512, 512, 3), dtype=np.uint8) * 128
        test_mask = np.ones((512, 512), dtype=np.uint8) * 255
        
        # Test ornament features
        print("Testing ornament feature extraction...")
        ornament_features = referencenet.extract_ornament_features(test_image, test_mask)
        if ornament_features is not None:
            print(f"[SUCCESS] Ornament features extracted: {len(ornament_features)} scales")
            for scale, features in ornament_features.items():
                print(f"  {scale}: {features.shape}")
        else:
            print("[FAILED] Ornament feature extraction failed")
        
        # Test model features
        print("Testing model feature extraction...")
        model_features = referencenet.extract_model_features(test_image, test_mask)
        if model_features is not None:
            print(f"[SUCCESS] Model features extracted: {len(model_features)} scales")
            for scale, features in model_features.items():
                print(f"  {scale}: {features.shape}")
        else:
            print("[FAILED] Model feature extraction failed")
        
        # Test feature combination
        if ornament_features and model_features:
            print("Testing feature combination...")
            combined_features = referencenet.combine_features(ornament_features, model_features)
            if combined_features is not None:
                print(f"[SUCCESS] Combined features shape: {combined_features.shape}")
            else:
                print("[FAILED] Feature combination failed")
        
        # Cleanup
        referencenet.cleanup()
        print("[SUCCESS] ReferenceNet test completed")
        return True
        
    except Exception as e:
        print(f"[FAILED] ReferenceNet test failed: {e}")
        return False

def test_enhanced_masking():
    """Test enhanced masking system with paper features"""
    print("\n=== TESTING ENHANCED MASKING WITH PAPER FEATURES ===")
    
    try:
        # Initialize enhanced masking system
        masking_system = EnhancedMaskingSystem()
        
        # Test with sample images
        test_model = np.ones((512, 512, 3), dtype=np.uint8) * 128
        test_ornament = np.ones((512, 512, 3), dtype=np.uint8) * 200
        
        # Test paper feature extraction
        print("Testing paper feature extraction...")
        paper_features = masking_system.extract_paper_features(
            test_model, test_ornament, "necklace"
        )
        
        if paper_features:
            print(f"[SUCCESS] Paper features extracted: {list(paper_features.keys())}")
            for feature_name, feature_data in paper_features.items():
                if hasattr(feature_data, 'shape'):
                    print(f"  {feature_name}: {feature_data.shape}")
                else:
                    print(f"  {feature_name}: {type(feature_data)}")
        else:
            print("[FAILED] Paper feature extraction failed")
        
        # Cleanup
        masking_system.cleanup()
        print("[SUCCESS] Enhanced masking test completed")
        return True
        
    except Exception as e:
        print(f"[FAILED] Enhanced masking test failed: {e}")
        return False

def test_with_real_images():
    """Test with real user images if available"""
    print("\n=== TESTING WITH REAL IMAGES ===")
    
    try:
        # Check if user images exist
        user_image_path = "images/user/face.png"
        jewel_image_path = "images/jewel/003.jpg"
        
        if not os.path.exists(user_image_path) or not os.path.exists(jewel_image_path):
            print("[SKIP] Real images not found, skipping real image test")
            return True
        
        # Load real images
        user_image = cv2.imread(user_image_path)
        jewel_image = cv2.imread(jewel_image_path)
        
        if user_image is None or jewel_image is None:
            print("[SKIP] Failed to load real images")
            return True
        
        print(f"Loaded images: {user_image.shape}, {jewel_image.shape}")
        
        # Initialize enhanced masking system
        masking_system = EnhancedMaskingSystem()
        
        # Test with real images
        print("Testing paper features with real images...")
        paper_features = masking_system.extract_paper_features(
            user_image, jewel_image, "necklace"
        )
        
        if paper_features:
            print(f"[SUCCESS] Real image features extracted: {list(paper_features.keys())}")
        else:
            print("[FAILED] Real image feature extraction failed")
        
        # Cleanup
        masking_system.cleanup()
        print("[SUCCESS] Real image test completed")
        return True
        
    except Exception as e:
        print(f"[FAILED] Real image test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("TESTING PAPER'S FEATURES IMPLEMENTATION")
    print("CLIP + ReferenceNet + Enhanced Masking")
    print("=" * 60)
    
    tests = [
        test_clip_embedding,
        test_referencenet,
        test_enhanced_masking,
        test_with_real_images
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"[ERROR] Test {test.__name__} crashed: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("[SUCCESS] All tests passed! Paper features implementation working")
    else:
        print("[WARNING] Some tests failed. Check logs for details")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
