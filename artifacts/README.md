# Artifact status

The six original hardware model checkpoints and the fourteen Stage 1 measurement files covering all 280 clean inputs are included under `results/`. The checkpoints were recovered from the original experiment archive, safely loaded, and checked against their Git blob hashes. The original simulation configuration is in `configs/original_suite.json`.

Run from the repository root:

```bash
sha256sum -c artifacts/HARDWARE_SHA256SUMS
python scripts/reproduce.py --target artifact-check
python scripts/revision/run_archived_audit.py
```

The archived audit reconstructs the A5 and A6 analyses and checks the radii with the corrected outward-rounded verifier. It does not submit hardware jobs or train models.

[manifest.json](manifest.json) distinguishes the hardware subset from the complete archive. The remaining 194 simulation checkpoints, preprocessing caches, full revision outputs and authoritative final paper/source/figures are not included in this update. The original 200-checkpoint folder was located; do not substitute retrained models or claim a complete reproduction of the entire paper from this checkout.

The repository is private. Final release and software licensing require author approval. The manuscript manifest identifies the previously supplied v46 PDF, not a later draft.
