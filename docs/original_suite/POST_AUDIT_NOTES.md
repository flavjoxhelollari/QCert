# Post-audit changes (2026-09-29)

This package is a forward-looking patch. It does **not** alter the frozen outputs already stored in `QTCERT_RESULTS`.

Changes:
- `certify.py`: explicit product/general online radii, `K_dev`-style denominator support through the selected encoder constant, optional stationarity charge `online_tau`, repeated-query test-shot accounting via `online_query_count`, structured contractivity diagnostics, and conservative safe-transfer drift using `K_sim + K_dev`.
- `experiments.py`: primary ACR is correctness-inclusive (`mean(correct * radius)`); conditional cACR is saved separately.
- `hardware.py`: corrected all-point hardware ACR summary and hardware figure aggregation.
- `qiskit_bridge.py`: barrier after the encoder for future hardware runs. This is not used retroactively to justify previous IBM executions.
- `02_ibm_hardware.ipynb`: fixed existing Marrakesh tag and disabled accidental Stage-1/2 resubmission.
- `run_architecture_attack_radii.py`: GPU-only diagnostic using frozen E9 checkpoints. It aborts rather than retraining if a checkpoint is missing.

Do not rerun E0--E9 into the frozen results directory with this patched package. Use it for the follow-up analyses / final validation only.
