"""Lantern: valuation of illiquid fixed-income instruments with calibrated uncertainty."""

import os

# The state-space filter multiplies many small (a few hundred square) matrices. OpenBLAS's
# default of one thread per core spends more time synchronising than computing at that size
# (measured 4-6x slower on a 16-thread laptop). Set before numpy is first imported; an
# explicit value in the environment wins.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

__version__ = "1.0.0"
