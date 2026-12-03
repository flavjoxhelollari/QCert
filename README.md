# QCert

**Certified Robustness for Hybrid Quantum Models on Noisy Hardware**

Flavjo Xhelollari · Tao Li · Juntao Chen

QCert certifies the robustness of hybrid quantum classifiers to classical input perturbations. It separates exact and sampled predictions in simulation and on hardware, and accounts for measurement uncertainty, the encoding structure, and the classical prediction margin.

[Methods](docs/METHODS.md) · [Reproduce results](docs/REPRODUCIBILITY.md) · [Hardware protocol](docs/HARDWARE.md) · [Artifact status](artifacts/README.md) · [Citation](CITATION.cff)

## Results

The manuscript evaluates four MNIST and Fashion-MNIST tasks, with experiments on IBM Marrakesh, Fez and Kingston. Local and margin-specific certificates reuse the same clean measurements.

| Processor | Task | Global vector ACR | Local margin ACR |
| --- | --- | ---: | ---: |
| Marrakesh | MNIST 3/8 | 0.0352 | 0.1125 |
| Marrakesh | Fashion Sn/AB | 0.0629 | 0.2323 |
| Fez | MNIST 3/8 | 0.0373 | 0.1160 |
| Fez | Fashion Sn/AB | 0.0618 | 0.2292 |
| Kingston | MNIST 3/8 | 0.0388 | 0.1486 |
| Kingston | Fashion Sn/AB | 0.0619 | 0.2052 |

Reported in manuscript version 46, Table 5. Incorrect clean predictions count as zero. All values use the general pre-encoding state constant under the channel and sampling assumptions. These are improvements in the certificates, not changes in the models' robustness. The six frozen hardware models and all 280 clean observations are included. The full simulation archive remains separate.

## Quick start

Python 3.12 is the CI environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[test]"
python examples/online_certificate.py
pytest -q
```

Install `.[quantum,data,test]` for Qiskit and the full simulation suite.

```python
from qtcert import certify_online

certificate = certify_online(
    model=model, clean_input=x, measured_features=z_hat,
    clean_shots=4096, future_shots=4096, delta=0.05,
    state_assumption="general", method="local_margin",
    max_radius=5.0,
)
print(certificate.label, certificate.radius)
```

The certificate is conditional on a valid device factorization and independent, stationary shots (or a justified drift allowance). The probability bound concerns joint issuance and failure for an admissible future query, not failure conditional on issuance. Zero radius means abstention; use positive radii strictly inside the ball. Numerical verification does not verify physical assumptions. See [methods](docs/METHODS.md).

## Reproduce the paper

```bash
python scripts/reproduce.py --target hardware
python scripts/reproduce.py --target artifact-check
python scripts/revision/run_archived_audit.py
python scripts/reproduce.py --target local-certificates
python scripts/reproduce.py --target smoke
```

The first command verifies the legacy archived claims without QPU access. The local analysis uses the included six frozen checkpoints and fourteen raw measurement files. The artifact check lists missing inputs and exits nonzero. The archived audit reruns A5/A6 with corrected interval endpoint conversion. It does not retrain missing models. The full simulation suite requires the quantum/data extras and can be run with `--target simulation`. See [reproducibility](docs/REPRODUCIBILITY.md) for coverage and remaining gaps.

Live hardware submission is a separate workflow and requires explicit opt-in. See [hardware protocol](docs/HARDWARE.md).

## Manuscript and artifacts

The target manuscript is **version 46 (43 pages)**. The [manifest](artifacts/manifest.json) identifies the exact supplied PDF. The PDFs and source already in [paper/](paper/) and [paper-downloads/](paper-downloads/) are historical snapshots, not the current version. A final manuscript snapshot and the remaining simulation archive must still be deposited before a complete public release.

## Repository

| Directory | Purpose |
| --- | --- |
| `qtcert/` | Model, certification, device and numerical verification routines |
| `examples/` | Minimal offline demonstration using synthetic measurements |
| `scripts/` | Reproduction and hardware commands |
| `scripts/revision/` | Original revision analysis code, preserved |
| `results/` | Tracked archived results |
| `artifacts/` | Reference manuscript and artifact manifest |
| `docs/` | Methods, provenance and reproduction instructions |
| `tests/` | Unit, equivalence and regression tests |
| `notebooks/`, `paper-downloads/` | Historical research records |

## Citation

See [CITATION.cff](CITATION.cff). The repository remains private. A public license and immutable artifact release are pending author approval and completion of the release checklist.
