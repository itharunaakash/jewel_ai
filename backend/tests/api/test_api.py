"""
Test script for Jewelry Try-On API
Demonstrates how to use the API endpoints
"""

import requests
import json
import os

# API base URL
BASE_URL = "http://localhost:8000"

def test_api():
    """Test the jewelry try-on API"""
    
    print("=== TESTING JEWELRY TRY-ON API ===")
    
    # Test 1: Check API status
    print("\n1. Testing API status...")
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"API Status: {response.status_code}")
        print(f"Response: {response.json()}")
    except Exception as e:
        print(f"Error connecting to API: {e}")
        return
    
    # Test 2: Upload user image
    print("\n2. Uploading user image...")
    user_image_path = "images/user/face.png"
    if os.path.exists(user_image_path):
        with open(user_image_path, "rb") as f:
            files = {"file": ("face.png", f, "image/png")}
            response = requests.post(f"{BASE_URL}/upload/user", files=files)
            print(f"Upload Status: {response.status_code}")
            if response.status_code == 200:
                user_data = response.json()
                print(f"User image uploaded: {user_data['filename']}")
                user_filename = user_data['filename']
            else:
                print(f"Upload failed: {response.text}")
                return
    else:
        print(f"User image not found: {user_image_path}")
        return
    
    # Test 3: Upload jewel image
    print("\n3. Uploading jewel image...")
    jewel_image_path = "images/jewel/003.jpg"
    if os.path.exists(jewel_image_path):
        with open(jewel_image_path, "rb") as f:
            files = {"file": ("003.jpg", f, "image/jpeg")}
            response = requests.post(f"{BASE_URL}/upload/jewel", files=files)
            print(f"Upload Status: {response.status_code}")
            if response.status_code == 200:
                jewel_data = response.json()
                print(f"Jewel image uploaded: {jewel_data['filename']}")
                jewel_filename = jewel_data['filename']
            else:
                print(f"Upload failed: {response.text}")
                return
    else:
        print(f"Jewel image not found: {jewel_image_path}")
        return
    
    # Test 4: Process jewelry try-on (using direct file upload)
    print("\n4. Processing jewelry try-on...")
    
    # Prepare files and data for multipart form
    with open(user_image_path, "rb") as user_file, open(jewel_image_path, "rb") as jewel_file:
        files = {
            "user_image": ("user.jpg", user_file, "image/jpeg"),
            "jewel_image": ("jewel.jpg", jewel_file, "image/jpeg")
        }
        data = {
            "jewelry_type": "necklace",
            "enhancement_strength": 0.7,
            "size_multiplier": 1.0
        }
        
        response = requests.post(f"{BASE_URL}/process", files=files, data=data)
    print(f"Processing Status: {response.status_code}")
    if response.status_code == 200:
        result_data = response.json()
        print(f"Processing successful!")
        print(f"Original result: {result_data['files']['original_result']['filename']}")
        print(f"Enhanced result: {result_data['files']['enhanced_result']['filename']}")
    else:
        print(f"Processing failed: {response.text}")
    
    # Test 5: List images
    print("\n5. Listing uploaded images...")
    response = requests.get(f"{BASE_URL}/images/user")
    print(f"User images: {len(response.json()['images'])}")
    
    response = requests.get(f"{BASE_URL}/images/jewel")
    print(f"Jewel images: {len(response.json()['images'])}")
    
    # Test 6: List results
    print("\n6. Listing results...")
    response = requests.get(f"{BASE_URL}/results")
    print(f"Results: {len(response.json()['results'])}")
    
    print("\n=== API TEST COMPLETED ===")

if __name__ == "__main__":
    test_api()
