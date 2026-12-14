# Reproducing the additional facility layout experiments

This directory contains code, protocols, result tables and seed-level
records for the reduced portfolios, sensitivity analyses and adapted
external benchmarks. It covers 6,870 runs in the main study and 542
follow-up runs.

From this directory, with Python 3.12 and NumPy installed, run:

    python scripts/reproduce_compact.py

The script verifies the file manifests and reproduces the paired comparisons
and benchmark summaries from saved seed-level objectives. The complete cutoff
layouts and frozen geometry fixtures are retained in the separate raw archive.

The journal downloads contain the same numerical records and analysis code.
Extract both ZIP files into the same directory to run the command above.

- [Computational supplement](computational_supplement.zip)
- [Seed-level results](seed_level_data.zip)
