"""Test-session setup for the real-robot tests.

On Windows, PyTorch and NumPy each load an OpenMP runtime and a NumPy product after
``import torch`` aborts; ``KMP_DUPLICATE_LIB_OK`` lets both stay loaded (as ``tests/conftest.py``).
h5py is imported before anything can load OpenCV's conflicting HDF5 DLLs.
"""

import os
import sys

if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import h5py  # noqa: E402, F401  (imported for its side effect on DLL resolution order)
