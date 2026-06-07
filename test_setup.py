"""
Test script to verify the multimodal liver cirrhosis detection setup.
Run this before training to ensure everything is working correctly.
"""

import os
import sys
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def test_basic_imports():
    """Test basic Python imports."""
    print("Testing basic imports...")

    try:
        import os
        import sys
        import numpy as np
        print("✓ Basic imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import failed: {e}")
        return False


def test_data_structures():
    """Test data structure creation without TensorFlow."""
    print("Testing data structures...")

    try:
        # Test numpy array creation (simulating data loading)
        mock_shape = (256, 256, 32)
        test_array = np.random.rand(*mock_shape).astype(np.float32)

        assert test_array.shape == mock_shape, f"Wrong shape: {test_array.shape}"
        assert test_array.dtype == np.float32, f"Wrong dtype: {test_array.dtype}"
        assert 0 <= test_array.min() <= test_array.max() <= 1, "Values not in [0,1] range"

        print("✓ Data structure test passed")
        return True
    except Exception as e:
        print(f"❌ Data structure test failed: {e}")
        return False


def test_file_structure():
    """Test that all required files exist."""
    print("Testing file structure...")

    required_files = [
        'basic_liver_cirrhosis_cnn.py',
        'requirements.txt',
        'README.md',
        'prepare_dataset.py',
        'config.ini'
    ]

    missing_files = []
    for filename in required_files:
        if not os.path.exists(filename):
            missing_files.append(filename)

    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    else:
        print("✓ All required files present")
        return True


def test_config_file():
    """Test configuration file parsing."""
    print("Testing configuration file...")

    try:
        import configparser
        config = configparser.ConfigParser()
        config.read('config.ini')

        # Check required sections
        required_sections = ['model', 'training', 'data']
        for section in required_sections:
            if not config.has_section(section):
                print(f"❌ Missing config section: {section}")
                return False

        # Check some key values
        model_type = config.get('model', 'model_type', fallback='multimodal')
        batch_size = config.getint('training', 'batch_size', fallback=8)

        print(f"✓ Config loaded: model_type={model_type}, batch_size={batch_size}")
        return True

    except Exception as e:
        print(f"❌ Config test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("Running Multimodal Liver Cirrhosis Detection Tests")
    print("=" * 50)

    tests = [
        test_basic_imports,
        test_data_structures,
        test_file_structure,
        test_config_file
    ]

    passed = 0
    total = len(tests)

    for test in tests:
        try:
            if test():
                passed += 1
            print()
        except Exception as e:
            print(f"❌ Test crashed: {e}")
            print()

    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 Basic setup tests passed!")
        print()
        print("Next steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Download dataset from: https://zenodo.org/records/18950333")
        print("3. Extract images.zip to ./data/")
        print("4. Create metadata.csv with patient labels")
        print("5. Run full test: python test_setup.py")
        print("6. Train model: python basic_liver_cirrhosis_cnn.py --mode train --data-path ./data")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("Make sure all files are in the correct location.")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())