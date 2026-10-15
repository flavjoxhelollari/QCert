# Revision notes for PI review

## What was preserved and added

The section order follows the PI-reviewed `main_paper.tex`: motivation and positioning, prediction objects/threat model, framework, methods, simulation results, Marrakesh results, limitations, conclusion, then proofs and reproducibility. The uploaded project also contains other historical main files; this revision compares against its root `main_paper.tex`.

All corrected definitions, assumptions, lemmas, propositions, corollaries and the online theorem from the newer draft are retained. The complete framework and proof appendix are compared in the checks, including inline proofs. In particular, zero means abstention; positive radii protect strict interiors; the finite-shot probability bounds joint issuance and failure, not failure conditional on issuance; and the direct-mode zero-coefficient convention requires a positive noise-adjusted margin. These repairs are not reverted to the older PI wording.

The later evidence remains:

- Controlled pre-encoding correlation example and its analytically known boundary: simulation control, not a hardware violation rate.
- Complementary attack searches and budget convergence, with the main results linked to Appendix B.3. These are adapted PGD/CW/binary-FAB searches on exact expected models, not standard AutoAttack, true minimum distances or attacks on the physical noisy device.
- CUDA-Q gate-level, parameter-shift and stored-endpoint checks (B.1–B.2). Shared classical components and the incomplete 11/12 export remain disclosed.
- Same-shot binary-margin refinement (Corollary 4, page 13; hardware results, Section 7.2). No new shots are claimed, clipped zeros remain abstentions, and the analytical 2444-shot budget is not presented as a measured hardware saving.
- Certified balls/brackets (Figure 10) and valid pixel realizations (Figure 11). These retain the original two hardware confirmations and charge reconstruction/reprojection errors.

## Where repetition was removed

| Edit | Where the retained information lives |
|---|---|
| Removed the introductory hardware-results paragraph and shortened contributions | Abstract headline; detailed results in Section 7 |
| Removed the third Lipschitz-margin positioning paragraph | Introduction and Related Work |
| Moved the secondary direct structured-model mode intact | Appendix A.8; all equations/assumptions retained |
| Consolidated stress counting/dependence caveats | Methods; result table and a short interpretation |
| Removed the second submitted-circuit-audit subsection | Methods establishes gate evidence versus assumptions; Appendix B.7 records the reported structural audit and availability limit |
| Moved numerical QPU accounting out of methods | Appendix B.7 |
| Removed duplicate sandwich panel from the former two-panel hardware figure | Figure 10 and the sandwich table retain that evidence; Figure 8 now shows hierarchy beside the hierarchy table |
| Folded PRE/POST and one-week replay into one subsection | Section 7.5; one supplementary PRE/POST margin figure retained |
| Removed repeated visualization explanation and moved technical pixel validation | Figure 10 caption and Appendix B.6 |
| Replaced the long repeated conclusion | Two paragraphs: guarantee, then findings |
| Merged trailing limitations into a numbered list | Section 8 |

## Feedback checked against the files

- **Venue:** ACM TIST explicitly confirmed; the uploaded IEEE class was a working layout. CCS XML/descriptions are now present.
- **Plan and job IDs:** restored as visible Appendix B.7 text, including the exact SHA-256. Their presence is checked in the compiled PDF.
- **Float dependency:** `float` is now loaded explicitly and all figures use `[tbp]`. The older build already obtained `float` through `algorithm`; the feedback's blanket compile-failure claim was not reproduced.
- **Type 3 fonts:** none found in the prior ACM package or the supplied PI PDF figure assets; none in the revised paper. The two redrawn figures embed TrueType fonts. Raster legacy plots wrapped in PDF have not gained resolution.
- **GPU TODO:** removed as a hidden source reminder. Missing original GPU/driver/software identifiers are stated as a timing-evidence limitation. Metadata from a different attack run is not substituted.
- **Email:** corrected to `li.tao@cityu.edu.hk`.
- **Availability and acknowledgment:** factual code/data access and IBM Quantum/CUDA-Q acknowledgment text added. The access-controlled repository is not described as public, and no funding or institutional endorsement is invented.

## Focus for the PI

1. Corollary 2 (bounded drift, page 11) and Theorem 1 (page 12): independently justified sensitivity/drift envelope and joint-event confidence semantics.
2. Hardware scope: circuit placement is auditable logical evidence; input-independent noise, independent shots and stationarity remain physical assumptions. Product-state radii remain conditional.
3. Selected attacks: nominal pairwise confidence versus selection/familywise accounting. The seven-test union bounds and the week-replay non-reconfirmation are retained.
4. New quantitative evidence: same-shot ACR refinement, complementary-search upper bounds, and the reconstructed pixel map's error charges.

## Evidence that is still missing

- Fashion seed 2 affine-proxy CUDA-Q export: 1,000 rows, including 221 clean-correct found counterexamples; original checkpoint required. No replacement training or full audit is claimed.
- Original timing-run GPU, driver and software-version identifiers. The descriptive timing range is not a GPU-acceleration claim.
- Raw Runtime ISA input payloads are not in the supplied export. Stage 1/2's 300/129 QPU-seconds are dashboard figures, not reproduced metrics files. The manuscript now states these availability limits. The repository's provenance notes also identify the original six-candidate selection script as unarchived; the frozen plan itself and its verified hash are provided.
- The repository is access-controlled. Public archival release or reviewer access and factual author declarations remain author tasks.

The 103-claim verifier checks archived numerical outcomes; it does not recover missing payloads or experimentally establish the physical-channel assumptions. No new QPU run was needed or performed for the edits above.
