# Updated QCert manuscript and publication figures

Open `main_paper.tex` as the main document. Upload this entire ZIP into Overleaf;
all referenced publication figures are already under `figures/`.
The compiled preview is `main_paper.pdf` (30 pages).
Local build: `bash build.sh` or `latexmk -pdf main_paper.tex`.

This clean project includes only the 21 final figure PDFs, not the legacy raw
figure inputs. All PDFs in this package have no Type 3 fonts. Original cropped
artwork has been cleaned without changing the plotted data. New figures include
the requested overview edits, consistent colors and shared pixel-change scale.
Figure 9 now separates shared-scale certified neighborhoods, full-distance radius brackets and hardware margin intervals. The validated ACR/shot-budget numbers are retained. See `CHANGES.md` and the diff.

`verification/release_checks.json` records checked arithmetic, font/reference
checks and the remaining audit scope. No new QPU experiments are claimed.

One experimental export remains incomplete: Fashion seed 2 / affine-proxy CUDA-Q
verification (1000 rows including 221 found counterexamples). The original trained
checkpoints were absent from the uploads, and the manuscript discloses 11/12 cases.
To complete it in the existing notebook, run the self-contained cell in
`verification/run_missing_audit_in_colab.py` after its original globals are defined.
This needs no new attack search or QPU run. Do not claim completeness until it passes.

The separate `QCert_reproducibility.zip` contains figure data, plotting/editing
sources, numerical checks and archived legacy artwork. Its legacy inputs are not
publication assets; use only the cleaned PDFs in this project's `figures/` folder.
