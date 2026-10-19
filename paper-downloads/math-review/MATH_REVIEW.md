# Mathematical review for author proofreading

Basis: uploaded PDF 32 and the accompanying 132,452-byte LaTeX source. That source is byte-identical to the earlier uploaded source; PDF 32 still contains the old zero-radius statement. This revision starts from that upload, not from a wholesale rewrite of the last delivery. The previously approved Figure 9 is retained. Main sections, tables, experiment counts and computed results are preserved. Two displayed mathematical brackets are rounded outward, including their repetitions in the conclusion.

Read `main_paper_review.pdf` for yellow notes M1–M11 beside the relevant passages. `main_paper.pdf` hides the notes. This is a mathematical and reporting audit, not an independent validation of the physical-device assumptions.

## Fix first

| ID | Location in uploaded PDF 32 | Finding | Disposition |
|---|---|---|---|
| M1 | p. 3, Definition 2; pp. 8–9, online statements/algorithm; Appendix A-F | A clipped zero cannot certify a fresh query at the same input. The proof also establishes strict positivity only inside a positive radius, not necessarily at its boundary. | Corrected the definition, proposition, drift corollary, theorem, algorithm and proof together. Zero means abstention; positive radii protect the strict interior. |
| M2 | pp. 8–9, Proposition 3/Theorem 1; Appendix A-F/A-G | The justified event is **positive-radius issuance AND future label change**, for each adaptive adversary. It is not failure probability conditional on issuance, or a single simultaneous event for all future noisy queries. | Corrected the probability event and quantifier wording. Kept the two-sided clean and future concentration allocation. |
| M3 | p. 7, direct structured-model radius; pairwise definitions | When the propagated head coefficient is zero, a positive raw margin does not remove the finite-shot constraint. The numerator after the shot pad must be positive. Other ratio formulas also need a zero-head-difference convention. | Corrected the convention, added deterministic tie handling and positive-denominator conventions; defined the previously undeclared per-logit constant. No reported numbers changed. |
| M11 | Hardware bound display and conclusion | Rounding a certified lower bound upward or an adversarial upper endpoint downward overstates a formal interval. | Corrected displayed brackets to `0.0467 ≤ r_dev ≤ 0.9900` and `0.0616 ≤ r_dev ≤ 0.8044`. Computed bounds remain 0.0467530424 and 0.0616300540; attack distances remain 0.99 and 0.804375. Tabulated estimates keep their nearest-rounded display. |

The main-study structured model has nonzero diagonal gains, so the M3 zero-propagated-coefficient case is a general edge case, not evidence that the reported main-study table is invalid. The existing `qtcert/certify.py` direct-model branch should mirror the corrected convention before it is used on singular structured maps; experiment code is outside this paper-only revision.

A concrete counterexample to the old M1 definition: take a constant binary model, one clean shot and one independent future shot, each returning class 0 with probability 0.55. Hoeffding-based radii clip to zero, yet the same-input label disagreement probability is `2 * .55 * .45 = .495`, far above 0.05. Abstention removes those outcomes from the issued-certificate failure event. This is an actual counterexample to the old definition, not a conjectured hardware failure.


## Check before submission

| ID | Location | Question for the authors | Action in this revision |
|---|---|---|---|
| M4 | Assumption 2, Corollary 1, submitted-circuit audit | Does the hardware argument clearly distinguish an audited gate list from assumed input-independent physical noise, stable expected maps and independent shots? If a sensitivity bound is regional, does it cover the whole returned ball? | Made within-query independence explicit for Hoeffding. Highlighted the assumptions; did not claim that the audit proves them. General-state K removes the product-state assumption, not these others. |
| M5 | Beyond-boundary confirmations, the same-window bounds table, Figure 9 | Does the nominal 99% pairwise procedure get misread as 99% coverage conditional on reporting a successful confirmation, or as 99% familywise coverage? | Clarified the wording and Figure 9 caption. Retained the original pads and confirmations. Across seven tested procedures, the existing union bounds are 0.035 for attack events alone and 0.07 for clean plus attack events, under the concentration assumptions. No stronger familywise level is asserted. |
| M6 | Proposition 1; correlation control | Are the margin normalization, head and decoder explicit enough to reproduce the control, and is individual sharpness kept separate from end-to-end tightness? | Added the exact circuit, head coefficient, sensitivity constants and analytic boundary formula already used to obtain the reported control results. Defined trace distance, root fidelity and the local angle differences. The numerical control results are unchanged. |
| M7 | Pixel examples, the pixel reconstruction formula | Does the pixel guarantee identify the reconstructed preprocessing map, rather than claiming uniform identity with the unavailable original fitted object? | Scoped the reconstruction formula to that validated map. Retained the clean residual and attack reprojection charges and the separate PCA/pixel norms. A whole-dataset coordinate check is not a uniform operator-error bound. |
| M8 | Main-result table and seed-level tests | What null does the sign-flip test test, and what exchangeability/symmetry assumption makes it exact? Is the anchor audit clearly diagnostic in the comparison? | Marked for author verification. Retained all p-values and intervals. Do not call the test invalid without checking its protocol; equally, ten same-sign differences alone do not establish every required randomization assumption. |
| M9 | Complementary attacks and CUDA-Q appendix | Are found counterexamples, censored searches and the 11/12 export coverage kept separate? | Highlighted the existing limitations. No new attacks or missing-checkpoint audit are claimed. A stable search curve does not establish the true minimum boundary distance. |
| M10 | Corollary 2; replay section | Is tau a justified envelope covering the future times claimed, with the later map satisfying the required sensitivity? | Marked for author verification. The no-drift test is not an estimator of a uniform envelope. If an estimated envelope has failure probability delta_tau, add that probability to the guarantee budget unless the other allocations are reduced. |

The confidence statements in M5 are not being recomputed at a new familywise level. Such a change could alter the status of the marginal MNIST confirmation and requires an explicit reanalysis. The high-shot Fashion follow-up used fresh confirmation shots after candidate selection; that is different from selecting a result after inspecting those same confirmation shots.

## What checked out

- The product-state encoder bound, including mixed product states, follows from purification, multiplicativity of root fidelity and the trace-distance inequality used in Appendix A.
- The arbitrary-state local-rotation bound, its GHZ first-order example, and the measurement-vector bound are consistent with the stated trace-distance convention.
- Their individual sharpness does not establish that a trained model simultaneously saturates the chain. The manuscript already says this; keep it.
- Conditional on the clean observation, the adaptive test input is fixed before its independent future shots. This supports the online union-bound proof after M1/M2 are corrected.
- The binary shared-shot refinement correctly uses a two-sided clean event covering the observed label. Dependence among coordinates within a shot does not invalidate the scalar bound.
- The 2444-shot result and 8.35%/4.91% ACR gains are analytical recalculations of the archived observations. They remain unchanged and are not reduced-shot hardware experiments.

## Suggested proofreading order

1. M1–M3 and M11: read the definition, proposition, theorem and algorithm together.
2. M4 and M10: check the hardware assumptions and drift scope.
3. M5: check the confirmation confidence and selection wording.
4. M6–M7: check the constructed control and pixel-map normalization.
5. M8–M9: check statistical test assumptions and empirical attack scope.

See `REORGANIZATION.md` for the proposed moves. They have not been applied, so this proofread is not mixed with a structural rewrite. `uploaded_to_fixed.patch` records the exact source changes; `change_log.json` lists the mathematical edits.
