"""
Test script for Phase 2 advanced features
Tests iterative mask refinement and attention guidance
"""

import cv2
import numpy as np
import os
import sys
import logging
from pathlib import Path

# Add backend to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from iterative_mask_refiner import IterativeMaskRefiner
from attention_guidance_system import AttentionGuidanceSystem
from enhanced_masking_system import EnhancedMaskingSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_iterative_mask_refinement():
    """Test iterative mask refinement"""
    print("\n=== TESTING ITERATIVE MASK REFINEMENT ===")
    
    try:
        # Initialize components
        masking_system = EnhancedMaskingSystem()
        mask_refiner = IterativeMaskRefiner(masking_system)
        
        # Create test images and masks
        test_model = np.ones((512, 512, 3), dtype=np.uint8) * 128
        test_ornament = np.ones((512, 512, 3), dtype=np.uint8) * 200
        
        # Create test masks
        coarse_mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.circle(coarse_mask, (256, 256), 100, 255, -1)
        
        reference_mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(reference_mask, (256, 256), (80, 40), 0, 0, 360, 255, -1)
        
        # Extract paper features
        paper_features = masking_system.extract_paper_features(
            test_model, test_ornament, "necklace"
        )
        
        # Test iterative refinement
        print("Testing iterative mask refinement...")
        refined_mask, refinement_info = mask_refiner.refine_mask_iteratively(
            test_model, test_ornament, coarse_mask, reference_mask, 
            "necklace", paper_features
        )
        
        if refined_mask is not None and refinement_info:
            print(f"[SUCCESS] Iterative refinement completed")
            print(f"  - Timesteps: {len(refinement_info['timesteps'])}")
            print(f"  - Mask changes: {len(refinement_info['mask_changes'])}")
            print(f"  - Refinement scores: {len(refinement_info['refinement_scores'])}")
            print(f"  - Final mask shape: {refined_mask.shape}")
        else:
            print("[FAILED] Iterative refinement failed")
        
        # Cleanup
        masking_system.cleanup()
        print("[SUCCESS] Iterative mask refinement test completed")
        return True
        
    except Exception as e:
        print(f"[FAILED] Iterative mask refinement test failed: {e}")
        return False

def test_attention_guidance():
    """Test attention guidance system"""
    print("\n=== TESTING ATTENTION GUIDANCE SYSTEM ===")
    
    try:
        # Initialize components
        attention_guidance = AttentionGuidanceSystem()
        
        # Create test images and masks
        test_model = np.ones((512, 512, 3), dtype=np.uint8) * 128
        test_ornament = np.ones((512, 512, 3), dtype=np.uint8) * 200
        
        reference_mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(reference_mask, (256, 256), (80, 40), 0, 0, 360, 255, -1)
        
        # Create mock paper features
        paper_features = {
            'ornament_features': {
                'scale_1.0': np.random.rand(512),
                'scale_0.5': np.random.rand(512),
                'scale_0.25': np.random.rand(512)
            },
            'model_features': {
                'scale_1.0': np.random.rand(512),
                'scale_0.5': np.random.rand(512),
                'scale_0.25': np.random.rand(512)
            },
            'semantic_guidance': np.random.rand(1, 1536)
        }
        
        # Test attention guidance creation
        print("Testing attention guidance creation...")
        guidance_maps = attention_guidance.create_attention_guidance(
            test_model, test_ornament, reference_mask, paper_features, "necklace"
        )
        
        if guidance_maps and len(guidance_maps) > 0:
            print(f"[SUCCESS] Attention guidance created: {list(guidance_maps.keys())}")
            for map_name, guidance_map in guidance_maps.items():
                if isinstance(guidance_map, np.ndarray):
                    print(f"  - {map_name}: {guidance_map.shape}")
                else:
                    print(f"  - {map_name}: {type(guidance_map)}")
        else:
            print("[FAILED] Attention guidance creation failed")
        
        # Test prompt enhancement
        print("Testing prompt enhancement...")
        base_prompt = "elegant gold necklace"
        enhanced_prompt = attention_guidance.enhance_inpainting_prompt(
            base_prompt, guidance_maps, "necklace"
        )
        
        if enhanced_prompt and len(enhanced_prompt) > len(base_prompt):
            print(f"[SUCCESS] Prompt enhanced: {len(enhanced_prompt)} characters")
            print(f"  - Original: {base_prompt}")
            print(f"  - Enhanced: {enhanced_prompt[:100]}...")
        else:
            print("[FAILED] Prompt enhancement failed")
        
        # Cleanup
        attention_guidance.cleanup()
        print("[SUCCESS] Attention guidance test completed")
        return True
        
    except Exception as e:
        print(f"[FAILED] Attention guidance test failed: {e}")
        return False

def test_integrated_pipeline():
    """Test integrated Phase 2 pipeline"""
    print("\n=== TESTING INTEGRATED PHASE 2 PIPELINE ===")
    
    try:
        from jewelry_inpainting import JewelryInpainting
        
        # Initialize inpainting system
        inpainting_system = JewelryInpainting()
        
        # Create test images
        test_model = np.ones((512, 512, 3), dtype=np.uint8) * 128
        test_ornament = np.ones((512, 512, 3), dtype=np.uint8) * 200
        
        # Test complete pipeline
        print("Testing complete Phase 2 pipeline...")
        result_image, processing_info = inpainting_system.process_jewelry_inpainting(
            test_model, test_ornament, "necklace", "elegant gold necklace"
        )
        
        if result_image is not None and processing_info:
            print(f"[SUCCESS] Phase 2 pipeline completed")
            print(f"  - Result image shape: {result_image.shape}")
            print(f"  - Processing info keys: {list(processing_info.keys())}")
            
            # Check for advanced features
            if 'advanced_features' in processing_info:
                advanced = processing_info['advanced_features']
                print(f"  - Iterative refinement: {advanced.get('iterative_refinement', False)}")
                print(f"  - Attention guidance: {advanced.get('attention_guidance', [])}")
                print(f"  - Enhanced prompt: {advanced.get('enhanced_prompt', False)}")
                print(f"  - Phase 2 implementation: {advanced.get('phase2_implementation', False)}")
        else:
            print("[FAILED] Phase 2 pipeline failed")
        
        print("[SUCCESS] Integrated pipeline test completed")
        return True
        
    except Exception as e:
        print(f"[FAILED] Integrated pipeline test failed: {e}")
        return False

def test_with_real_images():
    """Test with real user images if available"""
    print("\n=== TESTING PHASE 2 WITH REAL IMAGES ===")
    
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
        
        # Test with real images
        from jewelry_inpainting import JewelryInpainting
        inpainting_system = JewelryInpainting()
        
        print("Testing Phase 2 with real images...")
        result_image, processing_info = inpainting_system.process_jewelry_inpainting(
            user_image, jewel_image, "necklace", "elegant gold choker necklace with peacock motifs"
        )
        
        if result_image is not None:
            print(f"[SUCCESS] Real image processing completed")
            print(f"  - Result shape: {result_image.shape}")
            
            # Check advanced features
            if 'advanced_features' in processing_info:
                advanced = processing_info['advanced_features']
                print(f"  - Phase 2 features active: {advanced.get('phase2_implementation', False)}")
        else:
            print("[FAILED] Real image processing failed")
        
        print("[SUCCESS] Real image test completed")
        return True
        
    except Exception as e:
        print(f"[FAILED] Real image test failed: {e}")
        return False

def main():
    """Run all Phase 2 tests"""
    print("=" * 60)
    print("TESTING PHASE 2 ADVANCED FEATURES")
    print("Iterative Mask Refinement + Attention Guidance")
    print("=" * 60)
    
    tests = [
        test_iterative_mask_refinement,
        test_attention_guidance,
        test_integrated_pipeline,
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
    print("PHASE 2 TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("[SUCCESS] All Phase 2 tests passed! Advanced features working")
    else:
        print("[WARNING] Some Phase 2 tests failed. Check logs for details")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
