# Virtual Jewelry Try-On System - Test Suite

This directory contains all test modules for the Virtual Jewelry Try-On System, organized by functionality and scope.

## Directory Structure

```
tests/
├── __init__.py                 # Test package initialization
├── conftest.py                 # Pytest configuration and shared fixtures
├── README.md                   # This file
├── api/                        # API endpoint tests
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_api_endpoints.py
│   ├── test_api_dynamic_scaling.py
│   └── test_api_user_images.py
├── system/                     # Core system functionality tests
│   ├── __init__.py
│   ├── test_enhanced_system.py
│   ├── test_enhanced_system_v2.py
│   └── test_enhanced_masking.py
├── features/                   # Feature-specific tests
│   ├── __init__.py
│   ├── test_paper_features.py
│   ├── test_phase2_features.py
│   ├── test_comprehensive_dynamic_scaling.py
│   └── test_dynamic_scaling_user_images.py
└── integration/                # Integration and end-to-end tests
    ├── __init__.py
    ├── test_inpainting_api.py
    └── test_user_images.py
```

## Test Categories

### API Tests (`api/`)
Tests for FastAPI endpoints and API functionality:
- **test_api.py**: Basic API functionality
- **test_api_endpoints.py**: Endpoint-specific tests
- **test_api_dynamic_scaling.py**: Dynamic scaling API tests
- **test_api_user_images.py**: User image upload API tests

### System Tests (`system/`)
Tests for core system functionality and components:
- **test_enhanced_system.py**: Enhanced system functionality
- **test_enhanced_system_v2.py**: Enhanced system v2 tests
- **test_enhanced_masking.py**: Enhanced masking system tests

### Feature Tests (`features/`)
Tests for specific features and capabilities:
- **test_paper_features.py**: Paper implementation features
- **test_phase2_features.py**: Phase 2 feature tests
- **test_comprehensive_dynamic_scaling.py**: Comprehensive dynamic scaling tests
- **test_dynamic_scaling_user_images.py**: Dynamic scaling with user images

### Integration Tests (`integration/`)
Tests for integration between components and end-to-end workflows:
- **test_inpainting_api.py**: Inpainting API integration tests
- **test_user_images.py**: User image processing integration tests

## Running Tests

### Prerequisites
Install test dependencies:
```bash
pip install -r requirements-test.txt
```

### Basic Test Execution

Run all tests:
```bash
python run_tests.py
```

Run specific test categories:
```bash
python run_tests.py --api          # API tests only
python run_tests.py --system       # System tests only
python run_tests.py --features     # Feature tests only
python run_tests.py --integration  # Integration tests only
```

Run fast tests only (exclude slow tests):
```bash
python run_tests.py --fast
```

Run with coverage report:
```bash
python run_tests.py --coverage
```

### Using pytest directly

Run all tests:
```bash
pytest
```

Run specific test files:
```bash
pytest tests/api/test_api.py
pytest tests/system/test_enhanced_system.py
```

Run tests with markers:
```bash
pytest -m "api"                    # API tests only
pytest -m "system"                 # System tests only
pytest -m "not slow"               # Fast tests only
pytest -m "integration"            # Integration tests only
```

Run with verbose output:
```bash
pytest -v
```

Run with coverage:
```bash
pytest --cov=. --cov-report=html
```

## Test Configuration

### Pytest Configuration (`pytest.ini`)
- Test discovery patterns
- Markers for test categorization
- Warning filters
- Output formatting

### Shared Fixtures (`conftest.py`)
- **test_images_dir**: Temporary directory for test images
- **sample_user_image**: Sample user image path
- **sample_jewelry_image**: Sample jewelry image path
- **test_output_dir**: Temporary directory for test outputs
- **mock_mediapipe_results**: Mock MediaPipe results for testing
- **supported_jewelry_types**: List of supported jewelry types

## Test Markers

Tests are categorized using pytest markers:

- `@pytest.mark.api`: API endpoint tests
- `@pytest.mark.system`: Core system functionality tests
- `@pytest.mark.features`: Feature-specific tests
- `@pytest.mark.integration`: Integration tests
- `@pytest.mark.slow`: Slow-running tests

## Writing New Tests

### Test File Naming
- Test files should start with `test_`
- Use descriptive names that indicate the functionality being tested
- Place tests in the appropriate subdirectory

### Test Function Naming
- Test functions should start with `test_`
- Use descriptive names that explain what is being tested
- Example: `test_jewelry_placement_with_valid_landmarks`

### Test Structure
```python
import pytest
from your_module import YourClass

class TestYourClass:
    def test_specific_functionality(self):
        """Test specific functionality with clear description."""
        # Arrange
        test_input = "test_value"
        expected_output = "expected_result"
        
        # Act
        result = YourClass().method(test_input)
        
        # Assert
        assert result == expected_output
```

### Using Fixtures
```python
def test_with_fixture(sample_user_image, test_output_dir):
    """Test using shared fixtures."""
    # Use the fixtures in your test
    assert os.path.exists(sample_user_image)
    assert os.path.exists(test_output_dir)
```

## Continuous Integration

Tests are designed to run in CI/CD environments:
- No external dependencies required for basic tests
- Mock external services and APIs
- Use temporary directories for file operations
- Clean up resources after tests

## Performance Testing

For performance-critical tests:
- Use `@pytest.mark.slow` for time-consuming tests
- Use `pytest-benchmark` for performance benchmarking
- Run performance tests separately from unit tests

## Coverage

Aim for high test coverage:
- Unit tests for individual functions
- Integration tests for component interactions
- End-to-end tests for complete workflows
- Edge case and error condition testing

## Best Practices

1. **Test Isolation**: Each test should be independent
2. **Clear Assertions**: Use descriptive assertion messages
3. **Mock External Dependencies**: Don't rely on external services
4. **Clean Up**: Always clean up resources after tests
5. **Documentation**: Document complex test scenarios
6. **Performance**: Keep tests fast and efficient
7. **Maintainability**: Write tests that are easy to understand and maintain
