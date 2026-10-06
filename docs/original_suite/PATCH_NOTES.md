# Journal-suite audit and changes

This folder is a revised copy of the supplied `qtcert_suite`; the original archive is untouched.

## Reproducibility
- Added a scientific-config lock so an altered run cannot silently reuse incompatible checkpoints/results.
- Added `artifact_index.csv` with file sizes and SHA-256 checksums.
- Preserved atomic result writes/resumption.

## Statistical reporting
- Sweep confidence bands are now computed across model seeds, task by task, instead of treating task x seed cells as independent replicates.
- E1 paired-plot annotations use Holm-adjusted sign-flip p-values.
- E2 outputs explicitly distinguish theorem-matched checks from diagnostics/model-adequacy checks.
- The beta line is documented as a per-certificate finite-shot confidence reference, not a familywise test-set guarantee.
- Hardware inference is seed-level; query-event Clopper-Pearson intervals are retained as descriptive intervals only.

## Figure/reporting fixes
- Structured-model PGD curves are no longer overlaid as if they were Aer empirical curves.
- E3/E4/E5/E9 generate task-specific shaded-region plots with seed-level 95% t intervals.
- E2 has a formal-only validation figure in addition to detailed tables.

## IBM hardware protocol
- IBM execution remains in a separate notebook and is never launched by E0--E9.
- Replaced the old one-stage validation with an adaptive two-stage protocol.
- Stage 1 measures anchors and clean points on IBM and derives hardware-based certificate radii.
- Stage 2 creates and measures stress attacks at those hardware-derived radii.
- A calibration snapshot is saved at each stage to expose cross-stage drift.
- Added support for the current client-side IBM Sampler with a legacy fallback.

## Dependency pinning
- `qiskit==2.4.1`
- `qiskit-aer==0.17.2`
- `qiskit-ibm-runtime==0.50.0`

## Local verification completed
- Python static compilation: PASS.
- Notebook JSON validation: PASS.
- Six core regression tests: PASS.
- Real Qiskit/Aer execution was not possible in the packaging sandbox because Qiskit is not installed there; the Colab notebook therefore starts with an isolated smoke run before the full grid.
