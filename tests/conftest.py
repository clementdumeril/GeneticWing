"""Thread limits, read by NumPy and PyTorch when they are first imported: the arrays here are too small to share."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
