# Follow-up robustness and external comparison, 11 December 2026

This plan is recorded before generating degraded starts or running the
comparative searches below. The completed 6,870-run study and its results
are already known. Its immutable files are not changed. This follow-up is
descriptive sensitivity evidence on reused cases, not a new confirmation.

Use the 32 default-available development instances in the original
start-sensitivity subset, without replacing or dropping any case. Produce
an adverse feasible start by maximizing the negative of the variable part
of the original objective: negate adj_weight and the preweighted wall
reward arrays, retain the feasibility bonus, and verify the identity
J_inverse = 2*beta_max - J_original. Start from the worst of the default
and its three axis reflections, run inverse G for 30 seconds, then inverse
ALNS (small_beam) for 60 seconds from the worst verified result. Store the
final lowest original-objective layout and preparation time. The target
drop is at least 15% of the default bonus-free objective. Report every
achieved drop and failure to reach the target; do not select cases after
observing their improvement or robustness results. Preparation is outside
the subsequent search budget and is not a deployable initializer.

Freeze all degraded layouts before the comparative searches. On each case,
compare G, P4, full PORT3-R and rotation (G,D), from both default and degraded
starts, using two evaluation seeds and 60 seconds, retaining all original
cutoffs. This gives 512 runs and includes same-phase default controls.
Both reduced orders are covered; full cyclic order follows the original
(instance index + evaluation seed) mod 3 rule and is reported. Common search
seeds match the original identity rule. Method/start/seed jobs are shuffled
within case; all of a case's runs use one pinned performance core. Original
operators, D duration/reset rules and independent audits are imported from
byte-frozen original files. Compare absolute final J and percentages on the
common default bonus-free scale; average seeds within case before inference.
Report within-size/fill effects and a descriptive equally weighted average
over the eight size/fill cells and geometry strata. Use 10,000 stratified
paired instance bootstraps, seed 20261211. Unresolved intervals are not
equivalence, and poor-start preparation is not included in the search time.

Also run (G,D) on all ten previously adapted external benchmark conditions,
three seeds and 60 seconds (30 runs), with the stored common starts and
the original balanced-order formula. Compare with the 120 previously
completed external runs with explicit cross-phase provenance. These are
five geometries, two outlines, not ten independent random instances.

Total: 32 adverse-start preparations and 542 comparative searches. Preserve
all cutoff layouts, schedules, seeds, timings and hashes. No publication,
upload or external communication is authorized. No P4-once/G+D policy is
tested or recommended by this plan.
