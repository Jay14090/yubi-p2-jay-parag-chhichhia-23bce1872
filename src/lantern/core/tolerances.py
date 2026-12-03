"""Numerical tolerances used by tests and runtime checks, in one place.

Solver tolerances that users may tune live in the YAML config (``solver``); these constants
are the fixed acceptance thresholds the code checks itself against.
"""

PRICE_PARITY = 1e-8  # per 100 face, pricing core vs QuantLib oracle
YIELD_PARITY = 1e-10  # absolute yield, pricing core vs QuantLib oracle
VECTOR_SCALAR_PARITY = 1e-10  # vectorised vs scalar pricing paths
PSD_EIGEN_FLOOR = -1e-9  # smallest eigenvalue accepted before a covariance is rejected
SYMMETRY_TOL = 1e-9  # max |P - P^T| relative to max |P|
