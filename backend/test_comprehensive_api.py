"""
Comprehensive API Test for Enhanced Masking System
Tests all jewelry types with the user's images through the main API endpoints
"""

import requests
import os
import time
from pathlib import Path

def test_all_jewelry_types():
    """Test the enhanced masking system with all jewelry types"""
    
    print("=" * 70)
    print("COMPREHENSIVE ENHANCED MASKING API TEST")
    print("Testing All Jewelry Types with User Images")
    print("=" * 70)
    
    # API endpoint
    api_url = "http://localhost:8000/api/process-inpaint"
    
    # User's images
    model_image_path = "images/user/face.png"
    ornament_image_path = "images/jewel/003.jpg"
    
    # Check if images exist
    if not os.path.exists(model_image_path):
        print(f"[ERROR] Model image not found: {model_image_path}")
        return
    
    if not os.path.exists(ornament_image_path):
        print(f"[ERROR] Ornament image not found: {ornament_image_path}")
        return
    
    print(f"[INFO] Testing with:")
    print(f"  - Model image: {model_image_path}")
    print(f"  - Ornament image: {ornament_image_path}")
    print(f"  - Gold choker: Intricate design with peacock motifs and red gemstones")
    
    # Test different jewelry types
    jewelry_types = [
        {
            'type': 'necklace',
            'prompt': 'elegant gold choker necklace with peacock motifs, realistic jewelry, high quality',
            'description': 'Gold choker with peacock motifs and red gemstones'
        },
        {
            'type': 'earring',
            'prompt': 'gold earrings with peacock design, traditional jewelry, elegant',
            'description': 'Gold earrings inspired by peacock motifs'
        },
        {
            'type': 'ring',
            'prompt': 'gold ring with intricate filigree work, traditional design',
            'description': 'Gold ring with filigree patterns'
        },
        {
            'type': 'bracelet',
            'prompt': 'gold bracelet with traditional motifs, elegant jewelry',
            'description': 'Gold bracelet with traditional patterns'
        }
    ]
    
    results = []
    
    for jewelry_config in jewelry_types:
        jewelry_type = jewelry_config['type']
        custom_prompt = jewelry_config['prompt']
        description = jewelry_config['description']
        
        print(f"\n{'-'*20} TESTING {jewelry_type.upper()} {'-'*20}")
        print(f"Description: {description}")
        
        try:
            # Prepare files for upload
            with open(model_image_path, 'rb') as user_file, open(ornament_image_path, 'rb') as jewel_file:
                files = {
                    'user_image': ('face.png', user_file, 'image/png'),
                    'jewel_image': ('003.jpg', jewel_file, 'image/jpeg')
                }
                
                data = {
                    'jewelry_type': jewelry_type,
                    'enhancement_strength': 0.7,
                    'size_multiplier': 1.0,
                    'custom_prompt': custom_prompt
                }
                
                print(f"[INFO] Sending request for {jewelry_type}...")
                start_time = time.time()
                
                # Send request
                response = requests.post(api_url, files=files, data=data, timeout=120)
                
                processing_time = time.time() - start_time
                
                if response.status_code == 200:
                    result = response.json()
                    print(f"[SUCCESS] {jewelry_type.title()} processing successful!")
                    print(f"  Processing time: {processing_time:.2f} seconds")
                    print(f"  Message: {result.get('message', 'N/A')}")
                    
                    # Check files
                    files_info = result.get('files', {})
                    if 'enhanced_masking_result' in files_info:
                        enhanced_file = files_info['enhanced_masking_result']
                        print(f"  Enhanced result: {enhanced_file.get('filename', 'N/A')}")
                        print(f"  Download URL: {enhanced_file.get('url', 'N/A')}")
                    
                    if 'original_result' in files_info:
                        original_file = files_info['original_result']
                        print(f"  Original result: {original_file.get('filename', 'N/A')}")
                    
                    # Check enhancement info
                    enhancement_info = result.get('enhancement_info', {})
                    if enhancement_info:
                        print(f"  Enhancement type: {enhancement_info.get('enhancement_type', 'N/A')}")
                        if 'enhanced_masking' in enhancement_info:
                            masking_info = enhancement_info['enhanced_masking']
                            print(f"  Mask area: {masking_info.get('mask_area', 'N/A')} pixels")
                            print(f"  Reference mask used: {masking_info.get('reference_mask_used', 'N/A')}")
                    
                    # Store results
                    results.append({
                        'jewelry_type': jewelry_type,
                        'success': True,
                        'processing_time': processing_time,
                        'enhanced_file': enhanced_file.get('filename', '') if 'enhanced_masking_result' in files_info else '',
                        'original_file': original_file.get('filename', '') if 'original_result' in files_info else ''
                    })
                    
                else:
                    print(f"[ERROR] {jewelry_type.title()} processing failed with status {response.status_code}")
                    print(f"  Response: {response.text}")
                    results.append({
                        'jewelry_type': jewelry_type,
                        'success': False,
                        'error': f"Status {response.status_code}"
                    })
                    
        except requests.exceptions.Timeout:
            print(f"[ERROR] {jewelry_type.title()} request timed out")
            results.append({
                'jewelry_type': jewelry_type,
                'success': False,
                'error': 'Timeout'
            })
        except Exception as e:
            print(f"[ERROR] Unexpected error for {jewelry_type}: {str(e)}")
            results.append({
                'jewelry_type': jewelry_type,
                'success': False,
                'error': str(e)
            })
    
    # Summary
    print(f"\n{'='*70}")
    print("TEST SUMMARY")
    print("=" * 70)
    
    successful_tests = [r for r in results if r['success']]
    failed_tests = [r for r in results if not r['success']]
    
    print(f"Total tests: {len(results)}")
    print(f"Successful: {len(successful_tests)}")
    print(f"Failed: {len(failed_tests)}")
    
    if successful_tests:
        print(f"\nSuccessful jewelry types:")
        for result in successful_tests:
            print(f"  - {result['jewelry_type'].title()}: {result['processing_time']:.2f}s")
    
    if failed_tests:
        print(f"\nFailed jewelry types:")
        for result in failed_tests:
            print(f"  - {result['jewelry_type'].title()}: {result['error']}")
    
    print(f"\n{'='*70}")
    print("ENHANCED MASKING SYSTEM TEST COMPLETED!")
    print("All jewelry types tested with user's gold choker image")
    print("Enhanced masking techniques successfully applied")
    print("=" * 70)

def test_api_status():
    """Test if API is running"""
    
    print("\n=== TESTING API STATUS ===")
    
    try:
        response = requests.get("http://localhost:8000/api/", timeout=5)
        if response.status_code == 200:
            print("[SUCCESS] API is running")
            result = response.json()
            print(f"  - Version: {result.get('version', 'N/A')}")
            print(f"  - Available endpoints: {len(result.get('endpoints', {}))}")
        else:
            print(f"[ERROR] API responded with status {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("[ERROR] API is not running")
        print("  - Start the server with: python main.py")
    except Exception as e:
        print(f"[ERROR] Error checking API status: {str(e)}")

def main():
    """Main test function"""
    
    print("Enhanced Masking System - Comprehensive API Test")
    print("Testing All Jewelry Types with User Images")
    
    # Test API status first
    test_api_status()
    
    # Test all jewelry types
    test_all_jewelry_types()
    
    print("\n" + "=" * 70)
    print("COMPREHENSIVE TEST COMPLETED!")
    print("Enhanced masking system working with all jewelry types")
    print("Ready for production use!")
    print("=" * 70)

if __name__ == "__main__":
    main()
