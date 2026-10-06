Stage 1/2 protocol on the frozen hardware models (2 tasks x 3 seeds), run 2026-10-06 against the
qiskit-ibm-runtime fake backends FakeMarrakesh, FakeFez, FakeTorino (stored calibration data + Aer
noise model; no QPU). Produced by `bash scripts/campaign.sh fake` (or the per-backend commands in
README). The ibm_marrakesh hardware rows are the archived 2026-09-29 run, for comparison.
ACR is correctness-inclusive over 60 clean points per task; general-K online radius = product-K / 2 (q = 4).
stress_* count online-mode Stage-2 queries at 0.999x the device-derived radius.
