#!/usr/bin/env python3
"""
Test runner for the Virtual Jewelry Try-On System.

Usage:
    python run_tests.py                    # Run all tests
    python run_tests.py --api              # Run only API tests
    python run_tests.py --system           # Run only system tests
    python run_tests.py --features         # Run only feature tests
    python run_tests.py --integration      # Run only integration tests
    python run_tests.py --fast             # Run fast tests only (exclude slow tests)
    python run_tests.py --coverage         # Run with coverage report
"""

import sys
import subprocess
import argparse
from pathlib import Path

def run_tests(test_type=None, fast_only=False, coverage=False, verbose=False):
    """Run tests with specified options."""
    
    # Base pytest command
    cmd = ["python", "-m", "pytest"]
    
    # Add test path
    cmd.append("tests/")
    
    # Add test type filter
    if test_type:
        cmd.extend(["-m", test_type])
    
    # Add fast-only filter
    if fast_only:
        cmd.extend(["-m", "not slow"])
    
    # Add coverage
    if coverage:
        cmd.extend(["--cov=.", "--cov-report=html", "--cov-report=term"])
    
    # Add verbosity
    if verbose:
        cmd.append("-v")
    
    # Print command
    print(f"Running command: {' '.join(cmd)}")
    print("-" * 50)
    
    # Run tests
    try:
        result = subprocess.run(cmd, check=True)
        print("\n" + "=" * 50)
        print("✅ All tests passed!")
        return True
    except subprocess.CalledProcessError as e:
        print("\n" + "=" * 50)
        print(f"❌ Tests failed with exit code {e.returncode}")
        return False

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run Virtual Jewelry Try-On System tests")
    
    parser.add_argument(
        "--api", 
        action="store_true", 
        help="Run only API tests"
    )
    parser.add_argument(
        "--system", 
        action="store_true", 
        help="Run only system tests"
    )
    parser.add_argument(
        "--features", 
        action="store_true", 
        help="Run only feature tests"
    )
    parser.add_argument(
        "--integration", 
        action="store_true", 
        help="Run only integration tests"
    )
    parser.add_argument(
        "--fast", 
        action="store_true", 
        help="Run only fast tests (exclude slow tests)"
    )
    parser.add_argument(
        "--coverage", 
        action="store_true", 
        help="Run with coverage report"
    )
    parser.add_argument(
        "--verbose", "-v", 
        action="store_true", 
        help="Verbose output"
    )
    
    args = parser.parse_args()
    
    # Determine test type
    test_type = None
    if args.api:
        test_type = "api"
    elif args.system:
        test_type = "system"
    elif args.features:
        test_type = "features"
    elif args.integration:
        test_type = "integration"
    
    # Run tests
    success = run_tests(
        test_type=test_type,
        fast_only=args.fast,
        coverage=args.coverage,
        verbose=args.verbose
    )
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
