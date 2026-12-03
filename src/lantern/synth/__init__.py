"""Seeded synthetic bond market with hidden ground truth.

The generator writes public files (bonds, trades, curve, ratings) in the same format the
ingestion adapters accept for real data, and a separate ``truth`` directory that only the
evaluation layer may read (enforced by ``tests/property/test_truth_isolation.py``).
"""

from lantern.synth.market import SynthOutput, generate, write_output

__all__ = ["SynthOutput", "generate", "write_output"]
