"""On Windows, let PyTorch and NumPy each keep their own OpenMP runtime; set before either is imported."""
import os
import sys

if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
