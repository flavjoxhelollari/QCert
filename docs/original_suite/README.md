# qtcert: experiment suite for *Transferable Certified Robustness for Hybrid Quantum–Classical ML*

Complete, resumable experiment suite for the journal version of the QCE workshop paper.
It trains the hybrid models, computes every certificate mode, validates them adversarially,
runs all sweeps, and produces publication figures (95% CI bands, embedded fonts) and
statistics tables (paired tests, Holm correction, CSV + LaTeX). IBM hardware runs are a
**separate** stage that reuses the simulation outputs.

## Quick start (Google Colab Pro)

1. Upload this whole folder to Google Drive as `MyDrive/qtcert_suite` (it must contain `qtcert/`).
2. Open `notebooks/01_run_experiments.ipynb` in Colab and pick a **GPU** runtime (High-RAM helps Aer).
3. Run once with `SMOKE = True` (about 3 minutes; writes to `QTCERT_RESULTS_SMOKE`) to check the installation.
4. Set `SMOKE = False` and run the cells top to bottom. Results go to `MyDrive/QTCERT_RESULTS`.
5. **If Colab disconnects, re-run from the top.** Every finished unit is a file on Drive and is skipped.
6. Afterwards, run `notebooks/02_ibm_hardware.ipynb` for the real-device stage.

Command line (any machine): `python run_suite.py --root <results_dir> [--smoke] [--experiments E1,E2]`.

## Model and protocol (defaults = the workshop paper)

PCA-8 features (raw PCA coordinates of [0,1] images; every radius ε is an ℓ2 radius in this space)
→ affine + tanh front end → product-R_y encoding with scale α = 1 → depth-L hardware-efficient ansatz
(R_y R_z on every qubit, then a CNOT ring) → per-qubit ⟨Z⟩ → linear head. Main architecture
q = 4, L = 2. Total failure probability β = 0.05 (β/2 calibration, β/2 test), 12 anchors,
4096 shots, device proxy = Qiskit Aer with the **FakeBrisbane** noise model, routing and layout.

Tasks: MNIST 3-vs-8, Fashion Sneaker-vs-AnkleBoot, Fashion Pullover-vs-Coat, and MNIST {3,5,8}
(three classes, so the pairwise-margin tightening is exercised). **10 seeds**: with 5 seeds
an exact paired test cannot reach p < 0.0625; with 10 the minimum is p ≈ 0.002.

The PyTorch simulator is verified against Qiskit to ~1e-15 on every run (E0), so the same
checkpoint runs unchanged on Aer and on IBM hardware.

## Certificate modes

| Mode | What it certifies | Soundness |
|---|---|---|
| `sim` | simulator label, input ball (+ test-shot pad) | simulator only |
| `audit` | device agreement at the anchors, L_drift = 0 | **not** a ball certificate (audit) |
| `ball_safe` | device label on the ball, L_drift = 2·K_in | any CPTP device + classical readout |
| `ball_noise` | device label on the ball, L_drift = κ·K_in | the declared (calibrated) noise model |
| `ball_fit` | as above with κ fitted on anchors | audit only |
| `model_direct` | label of the declared device model, no anchors | the declared noise model |
| `online` | device label on the ball, from a device query at x itself | **any CPTP device + readout**, time-stationary |

`κ = max_i |1 − γ a_i|` for a device with global contraction γ and readout gains a_i;
calibrated values come from the backend's gate and readout errors on the physical qubits used.
`online` needs no drift-sensitivity assumption: ‖z_dev(x′) − z_dev(x)‖ ≤ K_in‖x′ − x‖ by
trace-distance contractivity and data processing, so the device's own query at x anchors
the certificate (radius = min_j (m_j/c_j − s_x − s_test)/K_in). This is the mode that makes a
non-vacuous, device-agnostic ball guarantee possible.

Every mode is computed with the paper's constants (general encoder bound α√q/2, per-logit head
coefficient 2·max‖w_k‖) and with the tightened, still-sound constants (pure-product encoder bound
α/2, pairwise coefficients ‖w_y − w_j‖). Main results use the tightened constants; E7 reports the gain.

## Experiments

| ID | Question | Grid (full config) | Main outputs |
|---|---|---|---|
| E0 | Is the implementation exact? | torch vs Qiskit (q ∈ {2,4,6,8}, L ∈ {1,2,4}); Aer ideal sampling; structured-device consistency; Hoeffding coverage | `stats/E0_*.csv/.tex` |
| E1 | How much certified radius survives transfer, per mode? | 4 tasks × 10 seeds × {structured_cal, Aer} × {boundary, coverage} anchors | `E1_certified_accuracy__*`, `E1_paired_slopes__*`, `stats/E1_main_table`, `E1_paired_tests` |
| E2 | Are the certificates sound on the device? | up to 150 certified points per model and mode; PGD at the certified radius + 8 random sphere probes; finite-shot device labels; plus empirical robust-accuracy upper bounds | `E2_validation`, `stats/E2_validation` (Clopper–Pearson) |
| E3 | Shot budget | N ∈ {256 … 32768} | `E3_shots__*` (pads ∝ N^−1/2, drift floor) |
| E4 | Anchors: how many, which? | {boundary, random, coverage} × {4 … 96} | `E4_anchors__*` (coverage ρ, ACR) |
| E5 | Where does the noise-aware ball become useful? | structured device, p ∈ {0 … 0.05} × readout ∈ {0 … 0.05} | `E5_noise_sweep` |
| E6 | Encoder scale α | α ∈ {0.25 … π/2}; α × N heat map | `E6_alpha__*`, `E6_alpha_shots_heatmap` |
| E7 | Value of the tightened constants | from E1 | `E7_ablation` (ratios, bootstrap CI, Holm p) |
| E8 | What blocks certification? | from E1 at ε_ref | `E8_abstention` |
| E9 | Width/depth scaling | (q,L) ∈ {4,6,8} × {2,4} | `E9_scaling` |
| — | Aer drift vs calibrated model; declared vs fitted κ | from E1 | `drift_diagnostics` |

## Statistics

* The unit of analysis is the **model seed**; test points are never pooled for inference.
* Curves: mean over seeds with a 95% t-interval band (clipped at 0 for non-negative quantities).
* Comparisons: paired over seeds, exact sign-flip permutation test (two-sided) and Wilcoxon
  signed-rank; effect size Cohen's d_z; ratio with a seed-bootstrap 95% CI; Holm correction
  within each task × device × strategy family.
* Soundness: violation counts with 95% Clopper–Pearson intervals; the dotted line is β.

## Workload and runtime

Full configuration: **200 trained models** (40 main, 60 for α, 100 for scaling), about **98k Aer
circuits** at 4096 shots, and about 3,900 result units. Measured Aer throughput here: 35–50 ms per
batched circuit per CPU core for q ≤ 6. Expect roughly **4–8 hours of Colab Pro time in total**,
dominated by training (GPU) and E1/E2 on Aer. This is an estimate; `logs/suite.log` records the
duration of every unit so you can project the remaining time after the first hour. The smoke
configuration finishes in about 3 minutes on one CPU.

Aer is used for q ≤ 6. At q = 8 heavy-hex routing yields 12 active qubits and about 70 s per
circuit, so q = 8 uses the calibrated structured device only (`aer_max_qubits` in the config).

Cost knobs (all in `SuiteConfig`): `seeds`, `n_cert`, `e2_points`, `e4_counts`, `e6_alphas`,
`e9_archs`, `devices`.

## Output layout (`QTCERT_RESULTS/`)

```
config.json                 full configuration of the run
logs/suite.log, manifest.jsonl, errors.log, analysis_errors.log   (versions, GPU, config hash)
checkpoints/                every trained model (state dict + config + training history)
cache/                      PCA features per task, device queries, E2 attacked points (npz)
raw/E1/                     per-point radii for every mode and bound variant
raw/E1_summary/, E1_diag/   per-model summaries and diagnostics (g_hat, pads, κ, coverage)
raw/E2/, E2_empirical/      validation records and empirical robust accuracy
raw/E3 … E9/                one summary row per unit
stats/                      tables (CSV + LaTeX)
figures/                    PDF (TrueType fonts embedded) + PNG
hardware/<backend_date>/    plan, job ids, calibration snapshots, results, summaries
```

## Hardware stage (`02_ibm_hardware.ipynb`)

Run after E1 and E2. Per model (default 2 tasks × 3 seeds = 6 models): 12 coverage + 12 boundary
anchors, 20 clean points (online certificates on hardware), and up to 20 + 20 attacked points
from E2 (online and noise-aware-ball modes). That is at most **504 circuits, about 2.1 M shots**,
submitted as one SamplerV2 parameter-sweep job per model with no error mitigation, twirling or
dynamical decoupling. The live calibration is snapshotted at submission; job ids are written to
Drive immediately; `fetch()` is safe to re-run. Check your plan's QPU allowance before submitting
and reduce `hw_seeds` or `hw_val_points` if needed. Repeat on a second backend or day (new tag)
to measure drift across devices and calibrations. Put your token in a Colab secret named
`QISKIT_IBM_TOKEN`.

## Assumptions to state in the paper

* The calibrated structured model is a declared model; E2 checks whether its certificates hold on Aer.
* `online` assumes the device does not change between the query at x and the query at x′.
* ε is an ℓ2 radius in raw PCA coordinates, not a pixel-space budget.
* Spectral norms come from a float64 SVD with a 1e-9 relative safety margin.
