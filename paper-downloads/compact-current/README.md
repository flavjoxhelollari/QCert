# QCert: compact ACM TIST author draft

The current 41-page PDF preserves the uploaded 48-page draft's results, proofs, text, 20 figure captions and 10 tables. It uses the supported `acmsmall` ACM TIST journal layout instead of the one-and-a-half-spaced `manuscript` layout. The paper size changes from US Letter to the template's 6.75-by-10-inch journal page. Body text stays at the class's 10-point setting; no custom margin or leading overrides were added. Thus the seven-page saving is a layout comparison, not a reduction of scientific content.

## Files and use

- `main_paper.pdf` and `main_paper.tex`: clean compact draft and source.
- `QCert_compact_TIST.zip` (beside the project in the repository): complete Overleaf project, compiled PDF, figures, archived numerical inputs and verification records.
- `pi_review.tex`: optional wrapper enabling the existing yellow PI-review headings. The clean PDF leaves these highlights disabled, as in the uploaded source.
- `figures/`: unchanged PDF figure assets; 22 are cited by the manuscript. Raster plots wrapped in PDF remain raster; no resolution increase is claimed.
- `uploaded_main_paper.tex`: exact uploaded source used as the comparison baseline.
- `uploaded_to_compact.patch`: complete source diff.
- `EXECUTION_MANIFEST.md`: original archived execution identifiers, also retained in source comments.

Upload the full project ZIP to Overleaf and select `main_paper.tex`. For local TeX Live, run `bash build.sh` (or `bash build.sh pi_review.tex` for highlighted review headings). The script uses the existing local TeX tree on this cloud machine if present; elsewhere it uses the normal installation. If a submission portal specifically requests ACM manuscript mode, change `acmsmall` back to `manuscript`; that will restore the longer review layout. No publisher-assigned DOI, rights, volume or acceptance metadata have been invented.

## Precision repairs

Seven inline formulas retained equation labels in the upload, causing an “Eq.” reference to resolve to a section, assumption or corollary number. These formulas are now numbered displays: pairwise margins, regional drift sensitivity, the affine structured model, deployed factorization, temporal drift, the correlation-control margin and expected-label attack confirmation. All 34 `eq:` labels now resolve to numbered equations and equation anchors. Equation numbers have therefore changed; references update automatically.

The expected-radius definitions now use explicit set-builder notation with `x' in X` inside the defining set, preserving their meaning. The general-state bound, anchor definitions and temporal-drift proof chain have readable line breaks. Every remaining body token matches the upload after documented layout normalization; the two equivalent definition blocks are recorded separately for review.

Tables 1 and 2 no longer shrink their entire contents into unreadably small type. Table 2 presents all original fields in three columns, with the three families as group headings and claim scope/status stacked. Every original data cell was checked. Two other unnecessarily narrowed tables use the available column width. Figures 9 and 10 remain beside their discussion, and the trailing sensitivity figures no longer generate nearly empty float pages. Figure bytes and all captions are unchanged.

## Meeting-note assessment and remaining author work

The online guarantee and bounded-drift result are on pages 13–14 (Corollary 2 and Theorem 1). These remain the priority for PI review. The existing plots already separate crowded seed intervals from the main certified-accuracy curves; Table 3 already uses mean plus/minus interval half-widths. Those results were preserved. No additional QPU jobs were run for this revision.

The measured campaign usage is 552 QPU-seconds (9.2 minutes). This must not be relabeled as 500 Runtime jobs. Fez and Torino remain calibration-derived noise-model simulations, explicitly distinguished from real Marrakesh hardware.

The CUDA-Q export remains an 11/12 audit: Fashion seed 2 affine proxy is missing 1,000 rows, including 221 clean-correct found counterexamples. Its original trained checkpoint is absent; the supplied repair cell still requires that checkpoint. No complete audit is claimed. Earlier timing-run environment metadata and author-supplied submission declarations/acknowledgments remain author tasks; this formatting revision does not supply or invent them.

## Verification

After building, run:

```sh
python verification/check_preservation.py
python verification/check_release.py
```

The checks use Python with NumPy, pandas, SciPy and PyMuPDF. They verify source preservation, all table data, equation anchors, unchanged figure bytes, numerical reanalysis, archived pixel lifts, attack counts, 20 distinct figure captions, absence of Type 3 fonts, unresolved references/citations and overfull boxes. Physical channel, stationarity and independent-shot assumptions remain assumptions; these checks do not validate them experimentally. Layout was also visually inspected at the tables, central theory, Figures 9–10 and final pages.
