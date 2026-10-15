# QCert — PI-based revision for ACM TIST

This revision uses the uploaded Version 393 `main_paper.tex` as its organizational baseline, carries forward the corrected mathematics and newer evidence, and removes repeated explanations. ACM TIST was explicitly confirmed by the author. The main document remains in the same supported `acmsmall,10pt` layout as the previous ACM release; no font, margin or spacing reduction is used to manufacture the content saving.

## Actual content reduction

Counts use TeXcount 3.1.1 with text + headings + captions and zero weight for equations; bibliography entries are excluded. They are comparable across these three source files, not directly to counts from another tool.

| Scope | Previous ACM source | Revised source | Reduction |
|---|---:|---:|---:|
| Main text, including abstract/captions/tables | 11,072 | 8,664 | 21.7% |
| Hardware section | 2,668 | 1,754 | 34.3% |
| Whole paper, including appendices | 13,314 | 11,067 | 16.9% |

The PI version's main-text count is 9,030 under this counter, versus 8,664 in the revision. Cross-template macro handling affects that comparison; the reduction estimates above compare only the two ACM sources. The full paper is longer than the PI version because it includes additional proofs and experimental details. The PDF is 38 pages, versus 41 in the last published ACM journal-layout file. Its main text ends on page 28, where the proof appendix begins. All ten tables and twenty figure labels remain; the duplicate sandwich panel has been removed.

## Use the files

- `main_paper.pdf` / `main_paper.tex`: revised clean PDF and main source.
- `QCert_TIST_PI_integrated.zip`: complete Overleaf project, including all necessary figures, numerical inputs and verification material.
- `QCert_TIST_figure_PDFs.zip`: only the 21 PDF assets actually cited by the revised manuscript.
- `REVISION_NOTES.md`: exact editorial decisions, checked feedback, scientific scope and remaining evidence gaps.
- `FIGURE_INDEX.md`: figure numbers, labels and PDF filenames.
- `pi_review.tex`: optional wrapper enabling the existing yellow section-heading highlights.
- `baselines/` and the two `*_to_revised.patch` files: unchanged comparison sources and exact diffs.
- `figure_sources/plot_hardware.py`: final-width redraws of the hardware hierarchy and certified-neighborhood figure, from archived observations only.
- `repro_code/`, `repro_data/`, `figure_data/`, `verification/`: portable archived numerical checks. Unused legacy figure assets are retained in the full project for provenance; the standalone figure ZIP contains only cited assets.

Upload the whole project ZIP to Overleaf, select `main_paper.tex`, and compile. Locally with a full TeX Live installation:

```sh
bash build.sh
python verification/check_revision.py
python verification/check_release.py
PYTHONPATH=repro_code python repro_code/scripts/verify_paper_claims.py --results repro_data
python verification/count_words.py  # requires TeXcount
```

The numerical checks require NumPy, pandas, SciPy and PyMuPDF. Regenerating the two revised plots also requires matplotlib; Pandoc is not required. `count_words.py --texcount /path/to/texcount.pl` supports a standalone TeXcount installation. The exact tool source/hash and counting weights are recorded in `verification/word_counts.json`. The optional highlight wrapper can be built with `bash build.sh pi_review.tex`. Neither the verification nor plotting commands submit QPU jobs.

If the submission portal requires `manuscript` mode, that option can replace `acmsmall`; the content cuts remain real, but the page count changes. `nonacm` suppresses unassigned publisher/rights metadata in this author draft. No acceptance, DOI, rights, funding or competing-interest claim has been invented.

## Verification and remaining limits

The complete framework and proof appendix match the corrected previous source, except for the documented relocation of the secondary direct-model subsection. All ten table environments match unchanged. All 34 equation labels have numbered-equation anchors. The new figure payloads match archived observations. All 103 archived hardware/architecture claims are reproduced; this does not independently verify physical noise assumptions, raw ISA inputs or dashboard QPU accounting. The final PDF has no Type 3 fonts, unresolved references or overfull boxes.

Known evidence gaps remain explicit: the 11/12 CUDA-Q endpoint export, absent original timing-run environment identifiers, and missing raw Runtime ISA inputs/Stage 1–2 dashboard usage records. Repository access is restricted. These are documented limitations, not completed exports or public archival deposits. No new training, quantum simulation experiment or QPU execution was performed for this editorial revision.
