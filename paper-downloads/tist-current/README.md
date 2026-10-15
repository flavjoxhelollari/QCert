# QCert — current ACM TIST author manuscript

This release applies items 1, 3 and 5 from the latest agreed list to the current uploaded LaTeX.

- `main_paper.pdf`: clean 49-page ACM author manuscript; yellow heading highlights are disabled.
- `main_paper.tex`: main document, using `acmart` manuscript mode and journal metadata `TIST`.
- `pi_review.tex`: optional wrapper that restores the existing yellow heading highlights for PI review.
- `figures/`: all 22 referenced figure PDFs. The two inherited PNG plots are wrapped losslessly in PDF; their raster resolution has not been increased.
- `figure_data/` and `verification/`: archived numerical inputs, source-preservation checks, exact sign-flip checks and release reports.
- `uploaded_main_paper.tex`: untouched uploaded baseline, for comparison.
- `uploaded_to_tist.patch`: exact source changes.

The statistics paragraph now states the independent-sign-reversal null, its symmetry condition, the replication unit and the exact minimum two-sided value 2/1024. It leads with the 1.63–3.14× effect size. Reported p-values, all ten tables, formulas, formal statements, attacks, radii and section order are preserved. Two line-break commands resolve ACM layout overflow. Twenty nonvisual figure descriptions were added.

Build locally with a full TeX Live installation: `bash build.sh`. The script recognizes the existing local TeX tree on this cloud machine; on other machines it uses the normal TeX installation. Upload the whole ZIP to Overleaf and select `main_paper.tex` as the main document. The optional `pi_review.tex` is for author review, not the clean manuscript.

The `nonacm` option suppresses unassigned publisher/rights fields in this author draft. No DOI, acceptance date, volume, issue, article number, funding or competing-interest assertion has been invented. ACM-assigned production metadata can be added after acceptance. Availability, funding, contributions, competing interests and the access-agreement-specific IBM acknowledgment were item 4 and remain an author-information task; this release does not claim to complete them.

## CUDA-Q audit status

The export still covers 11 of 12 task/seed/target cases. The missing Fashion seed 2 affine-proxy case has 1,000 verification rows, including 221 clean-correct successful counterexamples. Its original trained checkpoint was not found; the available small MNIST smoke-training checkpoints are different models. `verification/audit_export_check.json` records the original required checkpoint hash and measured export scope. `verification/run_missing_audit_in_colab.py` supplies the existing notebook repair cell. No new training, QPU run or complete audit is claimed.

The included attack-run metadata belongs to the complementary-attack simulation. It must not be used to infer the hardware/software environment of the earlier CPU/GPU timing experiment. The original environment metadata for that earlier full timing run were not in the supplied export; its source TODO is retained for the authors.

## Verification

After building, run:

```sh
python verification/check_conversion.py
python verification/check_release.py
```

These checks require Python with numpy, pandas, scipy and PyMuPDF. Reports confirm source preservation, exact sign-flip arithmetic, unchanged numerical ACR/shot-budget results, all 20 figure captions in order, no Type 3 fonts, no unresolved references/citations and no overflowing boxes. Independent-shot and physical-channel assumptions remain assumptions; these checks do not validate them experimentally.
