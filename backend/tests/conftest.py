"""
Pytest configuration and shared fixtures for the Virtual Jewelry Try-On System tests.
"""

import pytest
import os
import sys
import tempfile
import shutil
from pathlib import Path

# Add the backend directory to the Python path
backend_dir = Path(__file__).parent.parent
sys.path.insert(0, str(backend_dir))

@pytest.fixture
def test_images_dir():
    """Create a temporary directory for test images."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)

@pytest.fixture
def sample_user_image():
    """Provide a sample user image path for testing."""
    # This would typically point to a test image file
    return "images/user/face.png"

@pytest.fixture
def sample_jewelry_image():
    """Provide a sample jewelry image path for testing."""
    # This would typically point to a test jewelry image file
    return "images/jewel/003.jpg"

@pytest.fixture
def test_output_dir():
    """Create a temporary directory for test outputs."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)

@pytest.fixture
def mock_mediapipe_results():
    """Mock MediaPipe results for testing."""
    class MockLandmark:
        def __init__(self, x, y, z, visibility=1.0):
            self.x = x
            self.y = y
            self.z = z
            self.visibility = visibility
    
    class MockResults:
        def __init__(self):
            # Mock face landmarks (simplified)
            self.face_landmarks = type('obj', (object,), {
                'landmark': [MockLandmark(0.5, 0.5, 0.0) for _ in range(468)]
            })()
            
            # Mock pose landmarks
            self.pose_landmarks = type('obj', (object,), {
                'landmark': [MockLandmark(0.5, 0.5, 0.0) for _ in range(33)]
            })()
            
            # Mock hand landmarks
            self.left_hand_landmarks = type('obj', (object,), {
                'landmark': [MockLandmark(0.5, 0.5, 0.0) for _ in range(21)]
            })()
            
            self.right_hand_landmarks = type('obj', (object,), {
                'landmark': [MockLandmark(0.5, 0.5, 0.0) for _ in range(21)]
            })()
    
    return MockResults()

@pytest.fixture
def supported_jewelry_types():
    """List of supported jewelry types for testing."""
    return [
        'earring', 'nose_ring', 'bindi', 'necklace', 
        'bracelet', 'ring', 'watch'
    ]

# Test configuration
def pytest_configure(config):
    """Configure pytest with custom settings."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "api: marks tests as API tests"
    )
    config.addinivalue_line(
        "markers", "system: marks tests as system tests"
    )
