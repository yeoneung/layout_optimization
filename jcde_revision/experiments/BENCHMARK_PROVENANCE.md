# External input provenance

The byte-retained inputs are the MCNC/GSRC hard-block UCSC-format files
already present in `code_submission/benchmarks/` of the study archive.
They were copied before the additional searches; `input_manifest.json`
records their hashes. No benchmark geometry was selected or resized after
observing method quality.

Background distribution pages, checked 9 December 2026:

- MCNC netlist archive: https://s2.smu.edu/~manikas/Benchmarks/MCNC_Benchmark_Netlists.html
- GSRC hard/soft benchmark distribution: https://vlsicad.eecs.umich.edu/BK/GSRCbench/

These pages identify the benchmark families. The included files, not a
fresh download or an unrecorded conversion, define the exact inputs used.
Fixture JSON files record scaling, adapted/native fill, retained net
counts, excluded terminal pins, initialization and objective values.

The experiment uses hard rectangles with fixed orientation. Upward lattice
rounding and centroid pair-flow net conversion change the native problem;
results must not be compared directly with published native HPWL values.
