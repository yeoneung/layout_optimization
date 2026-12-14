# Additional computational study — JCDE-2026-730

Recorded before the additional comparative searches on 9 December 2026. The original development/frozen results and the user's archived-round diagnostics were already known when this plan was written. These are prespecified post-review comparisons, not a new unseen-instance confirmation. Existing archives and `original/` will not be changed.

## Primary reduced-portfolio experiment

Use all 240 attempted development instances and all 240 attempted frozen instances, reproducing the archived geometry, objective and common verified best-contact starts. Search coverage must match 236 and 237 initialized instances. Development uses three evaluation seeds; frozen uses two. Every run receives 60 post-initialization seconds and records 0, 0.1, 0.3, 1, 3, 10, 30 and 60 seconds. All scoring, reconstruction, verification, ALNS setup and control remain inside the existing search clock. Final audits are recorded separately.

Five methods are run in the same new phase: rotation over (P4,D), rotation over (G,D), D-only with incumbent resets, full PORT3-R, and G-only/M0 for timing drift. The archived search loop and ALNS kernel are imported from byte-frozen copies; only the selection policy is changed. ALNS weights and temperature persist between D rounds, while each round starts from the current best verified incumbent.

- **D duration in mixed portfolios:** the original rule, max(0.05 s, median duration of the last three construction rounds). Its induced D time share is reported for every variant; equality of this rule does not imply equal durations or equal time shares.
- **D-only:** replay the chronological *requested* D-round allowances recovered from the original canonical PORT3-R trace for the same instance and evaluation seed. Each allowance is computed from the last three preceding non-D durations, floored at 0.05 s. Repeat the last allowance once the recorded sequence is exhausted. If the original run never selected D, use its last construction-duration median, with the same floor. The original trace is a timing calibration, not a source of layouts or objective gains. D-only does not inherit a construction round or its gain.
- **Starting order:** two-arm order begins at `(instance_index + evaluation_seed) mod 2`. Full rotation starts at `(instance_index + evaluation_seed) mod 3` in the cyclic tuple (P4,G,D). Thus each development instance covers all three cyclic starts and both reduced-portfolio orders; frozen instances cover both two-arm orders and two cyclic starts. An additional, separately labelled PORT3-R run supplies the third cyclic start for every frozen instance with n >= 128. Report order-specific diagnostics. The original iteration-0 deterministic-construction convention is retained and disclosed.
- **Randomness:** a method-independent search seed is fixed by suite/geometry/cell/instance/evaluation-seed identity; method execution order is deterministically shuffled within each instance. Different methods consume different subsequent random streams. Pairing uses instance and evaluation seed; the instance remains the statistical unit.
- **Hardware:** eight single-threaded workers pinned to the same performance-core CPU IDs as the original protocol (0,2,4,6,8,10,12,14). No concurrent training workload. Environment, source hashes, initialization hashes, requested/actual D durations, time shares and independent feasibility/objective audits are retained.

## Analysis and decision criteria, fixed before the runs

Primary contrasts at 60 seconds are full PORT3-R minus (G,D), minus (P4,D), and minus reset D-only, separately by size/fill and suite. Report seed-averaged instance effects with equal geometry weights and 10,000 geometry-stratified paired bootstrap replicates, seed 20261209. Ten/30-second results, absolute objective values, bonus-free percentages, within-instance ranks and order diagnostics are secondary/descriptive. Intervals are pointwise, without a multiplicity claim; unresolved intervals do not establish equivalence.

A general assertion that the full set is needed is withheld unless the frozen comparison against *each* reduced portfolio has a positive 95% interval in at least six of eight cells, no cell mean is more than 1 original-scale percentage point worse, and the D-only result does not contradict the proposed recommendation. Even then, describe empirical support within the tested model rather than a universal necessity theorem. If a reduced portfolio matches or outperforms the full set, revise the recommendation to that finding; never preserve a three-arm recommendation by discarding adverse results. The one-point threshold is a descriptive cell-mean margin, not confidence-bound noninferiority.

The M0 rerun is compared with archived M0 to quantify timing drift. Report any material drift; do not combine phase timings silently.

## Matched-D-quantum sensitivity

On the first two initialized instances in each geometry/size/fill cell with n >= 128 of the development set, run full rotation, (P4,D) and (G,D), all using the same replayed D allowances as D-only. Use two evaluation seeds and the same balanced-order formula. This is a prespecified small diagnostic of duration-rule sensitivity, not a replacement for the primary full-suite experiment.

## Initialization robustness

For all attempted instances, verify and score the generator's withheld source packing; do not treat initialization failure as infeasibility. For the first two attempts per development geometry/size/fill cell, plus every development best-contact failure, construct a fixed candidate pool: the source packing, the default verified packing if available, and 16 random-order bottom-left first-fit attempts. Choose the lowest-objective verified candidate as a deliberately poor feasible start. Record every attempt and failed construction. This is the minimum in a fixed finite pool, not a globally worst layout.

Compare PORT3-R, M0 and M1 from default, source and poor starts, with two evaluation seeds and matched 60-second searches (10/30-second prefixes). Default failures remain in coverage; source/poor runs on those instances are reported separately. Primary cross-start reporting uses absolute final J and a common denominator `J0_default - beta_max` where the default exists. Do not compare percentages normalized by each alternative start as if they were a common scale. The subset and its limited power are explicit.

## External hard-block benchmark adaptation

Use the already archived MCNC ami33/ami49 and GSRC n100/n200/n300 block/net files, preserving their byte hashes. Map each net's distinct movable blocks to an undirected clique whose total edge weight is one; exclude terminal pins and report their exclusion. This gives a centroid rectilinear pair-flow proxy, not native HPWL, routed wirelength or a comparison against published floorplanner scores. Rotation is prohibited.

Prespecify outlines at nominal fills 0.90 and 0.80. Use one uniform integer scale per benchmark bringing its area-based outline to at most approximately 128 lattice cells per side; round dimensions *up* and report the scale, rounded dimensions, resulting fill and original-dimension approximation. Thus a verified scaled packing remains geometrically valid for the original rectangles after multiplication by the scale, with possible conservative clearance. The outline is determined from the conservatively rounded dimensions; report original as well as adapted fill.

Initialize without using a search result: verified best-contact first, followed if needed by a feasibility-only CP-SAT packing with fixed 30-second limit, fixed seed and one worker. Report successes/failures and initialization cost without replacing failed cases or enlarging an outline after seeing quality. Compare PORT3-R, M0, M1 and uninterrupted ALNS on every initialized case, three seeds, 60 seconds, common start and paired cutoff accounting. The five base geometries are not multiplied into independent instances by seeds or outline variants. Treat means/SDs as descriptive external-instance evidence; retain negative findings and domain limitations.

## Release and manuscript policy

Do not push or publish anything remotely. Supply the new CSVs, code and protocols in a separate local computational supplement with a clear entry point, or include the complete numerical results in the PDF supplement; remove claims that unpublished files are already available in the public repository. Remove revision-round jargon and internal workflow paths from journal-facing documents. Update all response quotations and locations after substantive edits. Keep responses black and only inserted/replaced manuscript content blue. Explicitly colour every newly added supplementary table, including captions and contents.
