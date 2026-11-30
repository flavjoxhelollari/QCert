# Provenance

This file records where every part of the repository came from, which code version produced
which archived result, and every known deviation between the code, the notebooks and the paper.

## Sources

| Source (Google Drive) | Used for |
|---|---|
| `qtcert_suite` (pre-audit package) | produced E0–E9 (notebook 01) and Stage 1/2 (notebook 02, run 2026-09-29 03:48–03:59 UTC) |
| `qtcert_suite_postaudit` (post-audit package) | produced the final validation (notebook 03) and the architecture attack search; **shipped here** |
| `QTCERT_RESULTS` | archived IBM Runtime outputs, copied into `results/` |
| Notebooks 01/02/03 | copied unmodified into `notebooks/` |

## Verbatim files

All files below are byte-identical to the Drive originals (SHA-256):

```
a46bf36d5ceb16ac2e9bc303407490ae08d1b1d2bcbe21db90cfe2c45bd56b69  qtcert/__init__.py
06d7b33eb968a98379e09d9f7d1946dcbcda725eb6e18e4199040a78f6dd6c7d  qtcert/attacks.py
f5015f2c570cf071131431734557eac8a590d995893a712174f69376ccca7d31  qtcert/certify.py
b909a6cec7520fcbc8a92229621baa3229faec845c1c9a1ea0dfb2fd93fb4b89  qtcert/data.py
6c421e8f55720def77265b0449877b483d9b130d4de5c3e3f56357e9419a912a  qtcert/devices.py
167e724f7283bc3f5a824862d08c70228c531741d264c5e91ea080f586e20c47  qtcert/experiments.py
87c80787004057fabb62f4081f757450d5f389da3e34a363dbd57337487fb239  qtcert/hardware.py
700cd819cfdf6ca3840c79da017c3919ddc0ce40783e50bf4b8cef84b2a6162b  qtcert/model.py
1cdff10ef454a167f48a2a3fa42c51ffac41a1cebe8569fbfc20fde7420c87bb  qtcert/plots.py
6ffb827d708cb5d948e7e0ff34f5886ea4eb5ddd874a9d5eaf9fe5e0d997bc16  qtcert/qiskit_bridge.py
7f19871ef39dbd7050f0f9b4d7e3f5790ef1e2ce52875f331fa2ed1d7a11ae3c  qtcert/stats.py
9625ca08b0bfe559b44d7eae5b8d7a271884fa9595095afd9c1251e9ea7f3f26  qtcert/train.py
d89e1a04c9f923b336c001c3afb27ba71bb4918dee5d4315dfdfdd5e47edc235  scripts/run_suite.py
cad985099e63113001edf38de2fde2d146c5713c21a46d12102b3555c0535521  tests/test_core.py
# from the pre-audit folder (post-audit hardware.py imports write_artifact_index from it)
e855026ab92a5ca28ecbbf39f88af9d9a7841ee11d5da5443a71bc7076021414  qtcert/storage.py
a2f7dc2dcc1e4b727e524d0f22d9d518c14d7b835ad324caaefb13141bbd06e2  qtcert/analysis.py
```

`qtcert/config.py` differs from the original only in path defaults (`root="results/run"`,
`data_cache="data"`, also in `smoke_config`); these fields are excluded from the config hash.

New code: `qtcert/final_validation.py` (notebook 03 as a library), `qtcert/paper_claims.py`,
`scripts/run_hardware.py`, `scripts/run_final_validation.py`, `scripts/verify_paper_claims.py`,
the tests other than `test_core.py`, and the packaging/CI files.

## Pre-audit vs post-audit certificates

Per point, the two `certify.py` versions give identical radii for `sim`, `audit`, `ball_noise`,
`ball_fit`, `model_direct` and `online_pure`. Differences:

1. **`ball_safe__pure_pairwise`**: pre-audit uses drift constant `L_drift = 2K`; post-audit uses
   `K + K_general = 3K` (more conservative). **The paper text (around line 432) describes 2K**,
   matching the archived numbers. Re-running E1 with this package gives smaller safe-ball radii.
   The authors should decide which is correct and align text, code and tables.
2. Post-audit adds `r_online_general`; pre-audit had none.
3. Pre-audit `summary_row` reported conditional ACR; post-audit reports correctness-inclusive
   ACR (the paper's definition) plus a separate cACR column.

## Paper numbers derived from specific inputs

* MNIST sandwich lower bound uses the PRE-block margin of the 8192-shot validation job.
* Fashion lower bound 0.0616 uses the 98 304-shot clean margin (the 8192-shot batch alone gives 0.0513).
* The Fashion high-shot follow-up was chosen **after** seeing the validation job; the familywise
  bound 0.035 accounts for this.

## Not archived / known gaps

* The script that selected the six frozen positive-control candidates was not archived; they are
  stored as data (`FROZEN_CANDIDATES`) and tested for consistency with Stage 1.
* Stage 1/2 QPU seconds (300 s / 129 s) come from the paper/IBM dashboard, not archived files.
* `paper/figures/` is not in the repository; there is no plotting code for the IBM figures.
* No LICENSE: choose one before making the repository public.

## Notebook issues (left unmodified in `notebooks/`)

* Notebook 03's "dry run" cell actually submits a job (the scripts here require `--submit`).
* Its shot-count markdown is stale (8192 shots were used).
* Its last cell references an undefined `SHOTS_ATTACK`.
* It contains a leftover ChatGPT remark in a markdown cell.

## Fixes to copied files

* `qtcert/hardware.py` line 413: `tv.mode == m` resolved to the pandas `DataFrame.mode` method,
  so `HardwareRun.analyze()` always raised `KeyError: False` while drawing the per-task hardware
  figures. Changed to `tv["mode"] == m`. The CSV outputs written before that point are unaffected.


## Manuscript v46 reconciliation

The preceding sections describe the original transfer study and are retained as historical provenance. They are not a complete description of the current paper. Publication figure files and plotting scripts now exist in the repository, so the earlier figure-availability bullet is historical. Revision analyses under `scripts/revision/` include local and margin certification, matched prediction targets, adaptive sampling and independent interval verification. The new `qtcert.online` and `qtcert.verification` modules are separate from the original hashed files and do not alter their outputs.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and [the reference manifest](../artifacts/manifest.json) for current artifact status and release gates. The historical safe-ball distinction remains unresolved at the archive level; the existing runner is not represented as an exact rerun of the pre-audit package.
