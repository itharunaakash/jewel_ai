"""
API Test Script for Enhanced Masking
Tests the API endpoints with the user's images
"""

import requests
import os
import time
from pathlib import Path

def test_api_with_user_images():
    """Test the API with user's specific images"""
    
    print("=== TESTING API WITH USER IMAGES ===")
    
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
    
    try:
        # Prepare files for upload
        with open(model_image_path, 'rb') as user_file, open(ornament_image_path, 'rb') as jewel_file:
            files = {
                'user_image': ('face.png', user_file, 'image/png'),
                'jewel_image': ('003.jpg', jewel_file, 'image/jpeg')
            }
            
            data = {
                'jewelry_type': 'necklace',
                'enhancement_strength': 0.7,
                'size_multiplier': 1.0,
                'custom_prompt': 'elegant gold choker necklace, realistic jewelry, high quality'
            }
            
            print(f"[INFO] Sending request to {api_url}")
            print(f"[INFO] Parameters: {data}")
            
            # Send request
            response = requests.post(api_url, files=files, data=data, timeout=120)
            
            if response.status_code == 200:
                result = response.json()
                print(f"[SUCCESS] API request successful!")
                print(f"  - Message: {result.get('message', 'N/A')}")
                print(f"  - Processing info: {result.get('processing_info', {})}")
                
                # Check files
                files_info = result.get('files', {})
                if 'enhanced_masking_result' in files_info:
                    enhanced_file = files_info['enhanced_masking_result']
                    print(f"  - Enhanced result: {enhanced_file.get('filename', 'N/A')}")
                    print(f"  - Download URL: {enhanced_file.get('url', 'N/A')}")
                
                if 'original_result' in files_info:
                    original_file = files_info['original_result']
                    print(f"  - Original result: {original_file.get('filename', 'N/A')}")
                
                # Check enhancement info
                enhancement_info = result.get('enhancement_info', {})
                if enhancement_info:
                    print(f"  - Enhancement type: {enhancement_info.get('enhancement_type', 'N/A')}")
                    if 'enhanced_masking' in enhancement_info:
                        masking_info = enhancement_info['enhanced_masking']
                        print(f"  - Mask area: {masking_info.get('mask_area', 'N/A')} pixels")
                        print(f"  - Reference mask used: {masking_info.get('reference_mask_used', 'N/A')}")
                
            else:
                print(f"[ERROR] API request failed with status {response.status_code}")
                print(f"  - Response: {response.text}")
                
    except requests.exceptions.ConnectionError:
        print(f"[ERROR] Could not connect to API at {api_url}")
        print("  - Make sure the server is running: python main.py")
    except requests.exceptions.Timeout:
        print(f"[ERROR] Request timed out (120 seconds)")
    except Exception as e:
        print(f"[ERROR] Unexpected error: {str(e)}")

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
    
    print("Enhanced Masking API Test")
    print("=" * 50)
    
    # Test API status first
    test_api_status()
    
    # Test with user images
    test_api_with_user_images()
    
    print("\n" + "=" * 50)
    print("API test completed!")
    print("\nTo start the API server:")
    print("  cd backend")
    print("  python main.py")
    print("\nThen run this test again to test the enhanced masking API!")

if __name__ == "__main__":
    main()
