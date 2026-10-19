# QCert mathematical proofreading edition

This revision uses the LaTeX uploaded with PDF 32. It preserves all ten table blocks, the abstract, introduction and the existing main section/subsection order. The conclusion changes only the outward rounding of its displayed formal brackets. It retains the previously approved Figure 9. No new experiments or changed empirical results are claimed.

- `main_paper_review.pdf`: **start here**; yellow review notes M1–M11 identify corrections and open author checks.
- `main_paper.pdf`: corrected paper without review notes.
- `main_paper.tex`: shared source; clean mode by default.
- `main_paper_review.tex`: wrapper enabling the notes and highlighted statements.
- `MATH_REVIEW.md`: prioritized findings, their status, and the remaining author decisions.
- `REORGANIZATION.md`: a concrete section/block-move proposal, intentionally not applied in this proofread.
- `uploaded_main_paper.tex`: untouched uploaded baseline.
- `uploaded_to_fixed.patch`: exact source changes against that baseline.
- `change_log.json`: edit inventory.
- `verification/`: numerical checks, source-preservation checks and PDF validation.

Upload the whole ZIP to Overleaf and select either `main_paper.tex` or `main_paper_review.tex` as the main document. Locally, run `bash build.sh` to build both versions using latexmk.

Formal fixes concern zero-radius abstention/strict boundaries, the joint issuance-and-failure probability event, zero sensitivity denominators and outward rounding of displayed brackets. Assumptions and interpretation issues remain explicitly marked for author review; this is not a statement that physical noise assumptions have been independently verified.

The 11/12 CUDA-Q export coverage is retained. The original trained checkpoints are still needed for the missing case. This package does not claim that the audit has been completed.
