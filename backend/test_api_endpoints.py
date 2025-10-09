#!/usr/bin/env python3
"""
Test script to verify all API endpoints work with /api prefix
"""

import requests
import json
import time

# Base URL for the API
BASE_URL = "http://localhost:8000"

def test_endpoint(method, endpoint, expected_status=200, data=None, files=None):
    """Test a single endpoint"""
    url = f"{BASE_URL}{endpoint}"
    
    try:
        if method.upper() == "GET":
            response = requests.get(url)
        elif method.upper() == "POST":
            response = requests.post(url, data=data, files=files)
        elif method.upper() == "DELETE":
            response = requests.delete(url)
        else:
            print(f"Unsupported method: {method}")
            return False
        
        print(f"{method} {endpoint} - Status: {response.status_code}")
        
        if response.status_code == expected_status:
            print(f"✓ {method} {endpoint} - PASSED")
            if response.headers.get('content-type', '').startswith('application/json'):
                try:
                    json_data = response.json()
                    print(f"  Response: {json.dumps(json_data, indent=2)[:200]}...")
                except:
                    print(f"  Response: {response.text[:200]}...")
            return True
        else:
            print(f"✗ {method} {endpoint} - FAILED (Expected: {expected_status}, Got: {response.status_code})")
            print(f"  Error: {response.text[:200]}...")
            return False
            
    except requests.exceptions.ConnectionError:
        print(f"✗ {method} {endpoint} - FAILED (Connection Error - Is the server running?)")
        return False
    except Exception as e:
        print(f"✗ {method} {endpoint} - FAILED (Error: {str(e)})")
        return False

def main():
    """Run all API endpoint tests"""
    print("Testing API endpoints with /api prefix...")
    print("=" * 50)
    
    # Test cases
    test_cases = [
        # Root endpoint
        ("GET", "/api/", 200),
        
        # List endpoints (should work without data)
        ("GET", "/api/images/user", 200),
        ("GET", "/api/images/jewel", 200),
        ("GET", "/api/results", 200),
        ("GET", "/api/supported-jewelry-types", 200),
        
        # Upload endpoints (will fail without files, but should return 422 for validation error)
        ("POST", "/api/upload/user", 422),
        ("POST", "/api/upload/jewel", 422),
        
        # Process endpoints (will fail without files, but should return 422 for validation error)
        ("POST", "/api/process", 422),
        ("POST", "/api/process-inpaint", 422),
        
        # Cleanup endpoint
        ("DELETE", "/api/cleanup", 200),
        
        # Download endpoint (will fail without filename, but should return 404)
        ("GET", "/api/download/nonexistent.jpg", 404),
    ]
    
    passed = 0
    total = len(test_cases)
    
    for method, endpoint, expected_status in test_cases:
        if test_endpoint(method, endpoint, expected_status):
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed! API endpoints are working correctly with /api prefix.")
    else:
        print("✗ Some tests failed. Check the output above for details.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
