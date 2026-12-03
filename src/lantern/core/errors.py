"""Typed errors. Every failure that could otherwise produce a silent NaN raises one of these."""


class LanternError(Exception):
    """Base class for all Lantern errors."""


class ConfigError(LanternError):
    """The configuration file is missing, malformed, or internally inconsistent."""


class DataError(LanternError):
    """Input data cannot be interpreted (missing required columns, unparseable values)."""


class LookAheadError(LanternError):
    """A component requested data timestamped after its as-of time."""


class ConventionError(LanternError):
    """An unsupported or inconsistent market convention was requested."""


class SolverError(LanternError):
    """A numerical solver failed to converge within its tolerance and iteration budget."""


class CurveError(LanternError):
    """The risk-free curve fit failed or violates a curve invariant."""


class CovarianceError(LanternError):
    """A covariance matrix lost symmetry or positive semi-definiteness."""


class CalibrationError(LanternError):
    """The conformal calibration layer has insufficient or invalid data."""


class OutputError(LanternError):
    """A valuation output failed a final sanity check (non-finite value, broken nesting)."""
