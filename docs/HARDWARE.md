# Hardware execution

Archived-data reproduction uses no IBM token and makes no QPU submissions. The historical protocol is preserved in [HISTORICAL_README.md](HISTORICAL_README.md).

Live submission uses `scripts/run_hardware.py` and `scripts/run_final_validation.py`. Start with their `--help` output and a plan/dry run. Only pass `--submit` after reviewing the circuit count, shot budget, backend and cost. Never commit credentials. Freeze the model, calibration, layout, execution IDs and validation plan before collecting confirmation shots.

The stress tests use the conditional product-state global vector radii; they are descriptive checks, not independent validation of a global physical channel or of conditional failure probabilities. Expected-device label changes require separate clean and perturbed margin confidence bounds. See the manuscript for confidence allocations.
