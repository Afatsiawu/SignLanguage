import sys
from unittest.mock import MagicMock

# Mock pandas before anything else
sys.modules["pandas"] = MagicMock()

try:
    import tensorflow as tf
    print(f"TensorFlow version: {tf.__version__}")
    print("Success! TensorFlow imported without crashing on pandas.")
except Exception as e:
    print(f"Failed to import TensorFlow: {e}")
    import traceback
    traceback.print_exc()
