"""
Test script for Jewelry Try-On API with Inpainting
Tests the new inpainting endpoint
"""

import requests
import json
import os

# API base URL
BASE_URL = "http://localhost:8000"

def test_inpainting_api():
    """Test the jewelry try-on API with inpainting"""
    
    print("=== TESTING JEWELRY TRY-ON API WITH INPAINTING ===")
    
    # Test 1: Check API status
    print("\n1. Testing API status...")
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"API Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error connecting to API: {e}")
        return
    
    # Test 2: Process jewelry try-on with inpainting
    print("\n2. Testing inpainting processing...")
    user_image_path = "images/user/face.png"
    jewel_image_path = "images/jewel/003.jpg"
    
    if not os.path.exists(user_image_path):
        print(f"User image not found: {user_image_path}")
        return
    
    if not os.path.exists(jewel_image_path):
        print(f"Jewel image not found: {jewel_image_path}")
        return
    
    try:
        with open(user_image_path, "rb") as user_file, open(jewel_image_path, "rb") as jewel_file:
            files = {
                "user_image": ("user.png", user_file, "image/png"),
                "jewel_image": ("jewel.jpg", jewel_file, "image/jpeg")
            }
            data = {
                "jewelry_type": "necklace",
                "enhancement_strength": 0.7,
                "size_multiplier": 1.0,
                "custom_prompt": "elegant gold necklace, perfect neck positioning, realistic jewelry, high quality, detailed, professional photography, natural lighting, sophisticated, photorealistic, 8k resolution"
            }
            
            print("Sending inpainting request...")
            response = requests.post(f"{BASE_URL}/process-inpaint", files=files, data=data, timeout=180)
            
            print(f"Inpainting Processing Status: {response.status_code}")
            if response.status_code == 200:
                result_data = response.json()
                print("Inpainting processing successful!")
                print(f"Original result: {result_data['files']['original_result']['filename']}")
                print(f"Inpaint enhanced result: {result_data['files']['inpaint_enhanced_result']['filename']}")
                print(f"Enhancement info: {result_data.get('enhancement_info', {})}")
            else:
                print(f"Inpainting processing failed: {response.text}")
                
    except Exception as e:
        print(f"Error in inpainting test: {str(e)}")
    
    # Test 3: Compare with regular processing
    print("\n3. Testing regular processing for comparison...")
    try:
        with open(user_image_path, "rb") as user_file, open(jewel_image_path, "rb") as jewel_file:
            files = {
                "user_image": ("user.png", user_file, "image/png"),
                "jewel_image": ("jewel.jpg", jewel_file, "image/jpeg")
            }
            data = {
                "jewelry_type": "necklace",
                "enhancement_strength": 0.7,
                "size_multiplier": 1.0
            }
            
            print("Sending regular processing request...")
            response = requests.post(f"{BASE_URL}/process", files=files, data=data, timeout=120)
            
            print(f"Regular Processing Status: {response.status_code}")
            if response.status_code == 200:
                result_data = response.json()
                print("Regular processing successful!")
                print(f"Original result: {result_data['files']['original_result']['filename']}")
                print(f"Enhanced result: {result_data['files']['enhanced_result']['filename']}")
            else:
                print(f"Regular processing failed: {response.text}")
                
    except Exception as e:
        print(f"Error in regular processing test: {str(e)}")
    
    # Test 4: List results
    print("\n4. Listing results...")
    try:
        response = requests.get(f"{BASE_URL}/results")
        if response.status_code == 200:
            results = response.json()['results']
            print(f"Total results: {len(results)}")
            for result in results[-3:]:  # Show last 3 results
                print(f"  - {result['filename']} ({result['type']})")
        else:
            print(f"Failed to list results: {response.text}")
    except Exception as e:
        print(f"Error listing results: {str(e)}")
    
    print("\n=== INPAINTING API TEST COMPLETED ===")

if __name__ == "__main__":
    test_inpainting_api()
