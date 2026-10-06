# QCert: Transfer-Aware Certified Robustness for Hybrid Quantum–Classical ML

Code, archived hardware results, and verification tooling for

> **Transfer-Aware Certified Robustness for Hybrid Quantum–Classical Machine Learning**
> Flavjo Xhelollari, Tao Li, Juntao Chen. ([`paper/`](paper/))

The package `qtcert` trains the hybrid models, computes every certificate mode (simulator,
anchor audit, safe/noise-aware transfer balls, declared-model direct, online device-measured),
validates them adversarially, runs all sweeps (E0–E9), and implements the two-stage IBM Quantum
protocol plus the pre-registered beyond-boundary validation on `ibm_marrakesh`.

## Check the paper's hardware numbers in under a minute (no QPU, no GPU)

```bash
pip install numpy scipy pandas            # enough for the verifier
python scripts/verify_paper_claims.py     # exit code 0 = all claims reproduced
```

This recomputes **103 numbers printed in the paper** directly from the archived IBM Runtime
outputs in [`results/`](results/): the hardware ACR table, the 0/104 in-radius stress result,
the appendix confidence/repeated-query table, the six positive-control candidates, the
statistically confirmed expected-device flips, both empirical robustness sandwiches
(`0.0468 ≤ r*_dev ≤ 0.990`, `0.0616 ≤ r*_dev ≤ 0.804`, gaps 21.2×/13.1× → 10.6×/6.5×), the
PRE/POST replay diagnostics, the familywise bound, and the architecture-level attack-search
counts. It also checks the frozen validation plan against its pre-registered SHA-256
(`3efdf5f5…c550f387`).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[quantum,data,test]"
pytest -q                                                            # 25 tests
```

`quantum` pins the exact Qiskit stack recorded in the Runtime job metadata
(`qiskit==2.5.2`, `qiskit-aer==0.17.2`, `qiskit-ibm-runtime==0.50.0`).

## Reproduce the simulation study (E0–E9)

```bash
python scripts/run_suite.py --root results/smoke --smoke     # ~3 min on one CPU core (sklearn digits)
python scripts/run_suite.py --root results/run               # full grid, ~4–8 h, GPU recommended
python scripts/run_suite.py --root results/run --experiments E1,E2 --no-analysis
```

Every unit writes one file and is skipped if it exists, so interrupted runs resume. A results
directory is locked to one scientific configuration (`config.json` hash); reusing it with a
different grid raises instead of silently mixing outputs. `logs/` records library versions,
the config hash and per-unit timing; `artifact_index.csv` lists every output with its SHA-256.

| ID | Question | Paper |
|---|---|---|
| E0 | Is the implementation exact? (torch ≡ Qiskit to ~1e-16, Aer sampling, structured device, Hoeffding coverage) | §5.1 |
| E1 | How much certified radius survives transfer, per mode? 4 tasks × 10 seeds × 2 devices × 2 anchor strategies | Table `tab:main`, Fig. `fig:main-curves` |
| E2 | Are certificates sound on the device? PGD + sphere probes at the certified radius | Table `tab:validation` |
| E3 | Shot budget | Fig. `fig:shots` |
| E4 | Anchor count and selection strategy | App. figures |
| E5 | Controlled noise sweep | App. figures |
| E6 | Encoder scale α and the α × N heat map | App. figures |
| E7 | Value of the tightened constants (from E1) | Fig. `fig:ablation` |
| E8 | Which budget blocks certification (from E1) | App. |
| E9 | Width/depth scaling | Fig. `fig:scaling` |

The architecture-level attack search of §6.6 (`fig:scaling`) runs on the frozen E9 checkpoints
and aborts rather than retraining if one is missing:

```bash
python scripts/run_architecture_attack_radii.py --root results/run --points-per-seed 30 \
    --max-radius 0.50 --rounds 7 --steps 40 --restarts 2
```

## IBM Quantum hardware (§6)

All hardware steps refuse to touch a QPU unless `--submit` is passed, and never resubmit a job
whose identifier is already recorded. Provide a token with `export QISKIT_IBM_TOKEN=...`.

```bash
# Stage 1/2: in-radius protocol (notebook 02)
python scripts/run_hardware.py --root results/run --backend ibm_marrakesh --tag <tag> plan
python scripts/run_hardware.py --root results/run --backend ibm_marrakesh --tag <tag> submit --stage 1 [--submit]
python scripts/run_hardware.py --root results/run --backend ibm_marrakesh --tag <tag> fetch --stage 1
python scripts/run_hardware.py --root results/run --backend ibm_marrakesh --tag <tag> prepare-stage2
python scripts/run_hardware.py --root results/run --backend ibm_marrakesh --tag <tag> submit --stage 2 [--submit]
python scripts/run_hardware.py --root results/run --backend ibm_marrakesh --tag <tag> fetch --stage 2
python scripts/run_hardware.py --root results/run --backend ibm_marrakesh --tag <tag> analyze

# Pre-registered beyond-boundary validation (notebook 03)
python scripts/run_final_validation.py --root results/run --tag <tag> plan       # freeze + SHA-256
python scripts/run_final_validation.py --root results/run --tag <tag> submit --submit --dry-run
python scripts/run_final_validation.py --root results/run --tag <tag> submit --submit
python scripts/run_final_validation.py --root results/run --tag <tag> analyze

# Later-window replay of the frozen plan (PRE + ATTACK, ~30 QPU-s; refuses above --max-qpu-seconds)
python scripts/run_final_validation.py --root results/run --tag <tag> replay --label <date> --submit
python scripts/run_final_validation.py --root results/run --tag <tag> replay --label <date>   # analyze
```

`--local-fake` (Stage 1/2) runs the full protocol against the `qiskit-ibm-runtime` fake backend
of the same name without an account.

### Reviewer follow-up campaign (`scripts/campaign.sh`, `qtcert/campaign.py`)

Extends the Stage 1/2 protocol, on the frozen E1 checkpoints, along the axes raised in review:

| Arm | What | Stage-1 cost |
|---|---|---|
| `cross_backend` | same 6 models on a second processor (default `ibm_fez`) | 264 circuits, 1.1 M shots |
| `scale` | 4 tasks × 10 seeds on `ibm_marrakesh` | 1760 circuits, 7.2 M shots (~33 QPU min) |
| `drift` | the 6 models in ≥3 calibration windows ≥24 h apart, tested against a simultaneous finite-shot band | 264 circuits per window |

```bash
bash scripts/campaign.sh budget
SUBMIT= bash scripts/campaign.sh cross_backend      # dry run first
bash scripts/campaign.sh cross_backend && bash scripts/campaign.sh cross_backend-finish
SCALE_SEEDS="0 1 2 3 4" bash scripts/campaign.sh scale && bash scripts/campaign.sh scale-finish
W=1 bash scripts/campaign.sh drift && W=1 bash scripts/campaign.sh drift-finish   # then W=2, W=3 on later days
bash scripts/campaign.sh report    # writes paper/generated/*.tex, filling Section "sec:campaign"
```

### Decision rules of the final validation (`qtcert/final_validation.py`)

With `s = √q·√(2 ln(4q/δ)/N)` (failure probability δ/2 per test, δ = 0.01):

* expected-device label flip at the attacked input **confirmed** iff `min_j (m_yj + c_yj·s) < 0`;
* clean expected label confirmed iff `min_j (m_yj − c_yj·s) > 0`;
* expected-device lower bound (Corollary `cor:rdev`): `r*_dev ≥ [min_j (m_yj/c_yj − s_x)/K_dev]_+`,
  reported with `K_dev = K_general` and, conditionally, `K_dev = K_general/2` (q = 4).

### Archived runs

| Job | Runtime ID | Shots | QPU s | Files |
|---|---|---|---|---|
| Stage 1 (6 models) | see `stage1_jobs.json` | 4096 | 300 | `stage1_*` |
| Stage 2 (6 models) | see `stage2_jobs.json` | 4096 | 129 | `stage2_*` |
| PRE/ATTACK/POST validation | `dau2rc3ojkfs738rf7p0` | 8192 | 41 | `final_validation/` |
| High-shot Fashion follow-up | `dau2vbrojkfs738rfdvg` | 98 304 | 54 | `final_validation/fashion_highshot_confirmation/` |
| One-week replay (PRE + ATTACK) | `db2m4au8v0ts73c32ve0` | 8192 | 28 | `final_validation/replay_20261006/` |

## Repository layout

```
qtcert/                 library (model, certificates, devices, experiments, analysis, hardware)
  final_validation.py   pre-registered validation protocol and decision rules (new, from notebook 03)
  paper_claims.py       recomputes the paper's hardware numbers from results/ (new)
scripts/                command-line entry points (suite, hardware, validation, verification)
tests/                  unit, equivalence and paper-claim tests
results/                archived IBM Marrakesh outputs and the architecture attack search
notebooks/              the original Colab notebooks, unmodified (historical record)
paper/                  manuscript source and PDF
docs/PROVENANCE.md      where every file came from, which code produced which result, known deviations
docs/original_suite/    README and audit notes shipped with the original Colab suite
```

## Statistical conventions

The model seed is the unit of analysis; test points are never pooled for inference. Curves are
seed means with 95% t-intervals; comparisons are paired over seeds (exact sign-flip test and
Wilcoxon) with Holm correction within each family. Hardware stress outcomes are correlated within
seed and point, so point-level Clopper–Pearson intervals are reported only descriptively. β and δ
are per-certificate budgets, not familywise guarantees over the evaluation set.

## Provenance

Read [`docs/PROVENANCE.md`](docs/PROVENANCE.md) before re-running anything against archived
outputs. In short: the simulation suite and Stage 1/2 ran with the pre-audit package; this
repository ships the post-audit package, which reports the same per-point radii for every mode
except the safe-transfer ball, and reports correctness-inclusive ACR directly.

## Citation

See [`CITATION.cff`](CITATION.cff).
