"""
Test runner script for GenAI Project
"""

import pytest
import sys
from pathlib import Path

def main():
    """Main test runner function"""
    
    # Add project root to path
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))
    
    print("🧪 Running GenAI Project Tests")
    print("=" * 50)
    
    # Test configuration
    test_args = [
        "--verbose",
        "--tb=short",
        "--durations=10",
        "--cov=src",
        "--cov-report=term-missing",
        "--cov-report=html:tests/coverage_html",
        "--junit-xml=tests/test_results.xml",
        "--disable-warnings",
    ]
    
    # Add test discovery path
    test_path = Path(__file__).parent
    test_args.append(str(test_path))
    
    # Run tests
    exit_code = pytest.main(test_args)
    
    if exit_code == 0:
        print("\n✅ All tests passed!")
    else:
        print(f"\n❌ Tests failed with exit code: {exit_code}")
    
    return exit_code

if __name__ == "__main__":
    sys.exit(main())