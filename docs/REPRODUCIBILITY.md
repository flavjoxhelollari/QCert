# Reproducing QCert

Reference: manuscript v46, 43 pages; [manifest](../artifacts/manifest.json). This checkout preserves the original experiment suite and its archived result verifier. The new API and runners do not rewrite historic results.

| Result | Source / command | Status |
| --- | --- | --- |
| Table 2 / simulation sweeps | `python scripts/reproduce.py --target simulation` | Full new execution; legacy configuration differences in provenance |
| Table 3 / four targets | `scripts/revision/qcert_rev.py:b1_four_targets` and revision notebook | Requires frozen models and calibration; not yet a standalone reproducible target |
| Figure 6 / adaptive sampling | `qcert_rev.py:b2_adaptive_montecarlo` and revision notebook | Requires frozen models and calibration |
| Table 5 / local and margin hardware radii | `--target local-certificates --archive-root PATH` | Six frozen checkpoints included; compares rounded reference values |
| Table 6 / attack brackets | Legacy verifier plus `scripts/revision/verify_brackets.py` | Global archived claims available; regenerate A6 and check with the archived audit |
| Appendix B.11 | `--target numerical-verification --archive-root PATH` | Table 5 independent recomputation; archived audit checks A5 and A6 |
| Table 12 / classical reference models | `scripts/revision/classical_baselines.py DATA_DIR` | Requires frozen preprocessing arrays |
| Figures | Original plotting scripts and revision notebook | Current publication figures and raw input map not yet fully synchronized |

## Commands

```bash
python scripts/reproduce.py --target hardware
python scripts/reproduce.py --target artifact-check --archive-root /path/to/frozen_archive
python scripts/reproduce.py --target local-certificates --archive-root /path/to/frozen_archive --output results/reproduced
python scripts/reproduce.py --target numerical-verification --archive-root /path/to/frozen_archive
python scripts/reproduce.py --target smoke
```

The first command is the existing legacy claim checker (not a check of all v46 numbers). The local runner uses the included exact archived checkpoints and Stage 1 clean measurements for the six hardware models by default; it checks the expected cohort sizes and fails when inputs are missing. It uses the new API, records per-input radii and compares aggregates with the manuscript to printed precision. It never trains replacement models. The default radius cap is 5, matching the original local revision analysis; results reaching the cap are reported separately.

The artifact root may contain a `hardware/` directory (original archive layout) or the processor directories directly. Checkpoints belong in `checkpoints/`. Only use trusted checkpoint files. The runner attempts safe weights-only loading; if historical checkpoint serialization is incompatible, convert it in a trusted environment rather than automatically allowing arbitrary pickle execution.

## Frozen environment

The existing `requirements.txt` and `pyproject.toml` specify minimum classical versions and pinned quantum packages. They are not an exact lock for every published run. Capture the original Python, PyTorch, NumPy, SciPy, Qiskit, torchvision and mpmath versions before tagging the release. Preserve the original preprocessing arrays, calibration snapshots, seeds, configuration hashes and checkpoint checksums.

## Release gates

- Upload the exact v46 PDF and source with all referenced figures, or update the reference manifest to a newer agreed version.
- Deposit the remaining 194 simulation checkpoints, with hashes; the six hardware checkpoints and 280 clean observations are included; include ISA audit and simulation/revision records.
- Record and verify the local result tables, adaptive trials, matched targets, and all reference figures against an immutable archive.
- Resolve the safe-ball historical configuration distinction documented in [PROVENANCE.md](PROVENANCE.md).
- Run CI and the complete archive checks from a clean environment. Obtain author approval for license and public access before release.


## Corrected numerical audit

Run `python scripts/revision/run_archived_audit.py` from the repository root after installation. This uses the original A5 and A6 analysis routines, the six frozen models and archived clean observations. The verifier now reads exact interval endpoints through `qtcert.verification`, without rounding them through mpmath's default precision. It verifies the reconstructed A5 rows and A6 bounds and checks Table 5 to its published precision. The separate public-API reproduction command is retained. These checks concern the archived numerical conditions, not physical channel validity.

The reported corrected rerun by the authors' other reviewer assistant passed all 1,120 checks and four attack bounds. The original corrected output CSVs were not supplied to this repository update; byte identity to that run is not claimed.
