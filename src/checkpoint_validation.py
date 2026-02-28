import sys

try:
    import tensorflow as tf
    import cv2
    import pandas as pd
    import numpy as np
    import matplotlib
    import sklearn
    
    print("--- Environment Check ---")
    print(f"Python Version: {sys.version}")
    print(f"TensorFlow Version: {tf.__version__}")
    print(f"OpenCV Version: {cv2.__version__}")
    print(f"Pandas Version: {pd.__version__}")
    print(f"NumPy Version: {np.__version__}")
    print(f"Matplotlib Version: {matplotlib.__version__}")
    print(f"Scikit-learn Version: {sklearn.__version__}")
    print("\n[SUCCESS] Environment Setup Complete!")
except ImportError as e:
    print(f"\n[ERROR] Missing library: {getattr(e, 'name', 'Unknown')}")
    print(f"Details: {e}")
    print("Please ensure you have activated your environment and installed all dependencies.")
except Exception as e:
    print(f"\n[ERROR] An unexpected error occurred: {type(e).__name__}: {e}")
