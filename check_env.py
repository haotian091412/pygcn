#!/usr/bin/env python3
import sys
print("Python version:", sys.version)
print("Python path:", sys.executable)
print("sys.path:", sys.path)

try:
    import tensorflow as tf
    print("TensorFlow version:", tf.__version__)
except ImportError as e:
    print("TensorFlow not found:", e)

try:
    import numpy as np
    print("NumPy version:", np.__version__)
except ImportError as e:
    print("NumPy not found:", e)

try:
    import scipy
    print("SciPy version:", scipy.__version__)
except ImportError as e:
    print("SciPy not found:", e)
