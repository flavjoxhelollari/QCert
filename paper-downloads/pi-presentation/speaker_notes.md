# PI meeting: what changed and why it matters

Use slides 1–8 for a ten-minute update. Slides 9–12 are backups. Figure numbers refer to the 38-page paper at commit `057bad8cb44521e1f2fc91930b4a7b922c5e9d85`.

Opening sentence:

> I kept the PI-reviewed organization and added evidence that addresses four questions: whether the attacks are implemented correctly, whether stronger searches change the picture, whether the assumptions are necessary, and whether the bounds can be tightened and explained more clearly.

## 1. What changed — 45 seconds

> The additions consist of computational experiments, reanalysis of existing hardware observations, and visualizations. We kept the trained models and original Marrakesh campaign fixed. The scientific question remains deployment-aware certification: which prediction object is protected, under which assumptions, and how conservative is the resulting radius? I will first explain the new evidence, then summarize the manuscript edits.

Emphasize that the final editing session integrated completed results; it did not execute a new QPU campaign. Same-shot reanalysis is a new analysis, not a new physical experiment.

## 2. Stronger attacks — 90 seconds

Question: **Could the apparent conservatism be an artifact of PGD or a small search budget?**

> We evaluated an adapted PGD/CW/binary-FAB ensemble on the frozen ideal simulator and affine Marrakesh proxy. The same 1000 inputs per task are reused across three seeds and two targets, so each budget level contains 12,000 model–input evaluations. Increasing the cumulative nominal gradient budget gives 3069, 3078 and 3080 counterexamples. Relative to final-profile PGD, the final ensemble has a median distance shortening of 0.63% on 3079 paired successes, but 283 endpoints improve by more than 10%. The typical change is small, with a meaningful tail of closer failures.

Explain why this helps:

> This directly tests dependence on the original search procedure. A closer found attack tightens an empirical upper bound; it does not change the certificate or establish the true boundary.

Precision:

- The 11 extra counterexamples across the three profiles reflect increasing ensemble budgets. Only **one** final-profile success is additional relative to final-profile PGD. Do not conflate those comparisons.
- These are exact expected-model searches. The affine proxy is not the physical noisy device.
- The method is an adapted ensemble, not a standard AutoAttack run.
- Counts repeat inputs across models and targets; they are not 12,000 independent images.
- If asked about the distribution or budgets, open backup slide 9 / paper Figure 14.

## 3. CUDA-Q gradients and endpoints — 75 seconds

Question: **Do the computations driving the attacks agree across implementations?**

> We extended the CUDA-Q forward check to parameter-shift gradients at the six frozen positive-control inputs and their stored attacks: twelve locations. CUDA-Q and PyTorch agree to about 10^-15 in logits and Jacobians. All six archived proxy flips are reproduced. Rerunning the same 80-step, six-restart PGD protocol through CUDA-Q also finds all six flips. This connects the implementation audit directly to the attack computation rather than stopping at clean predictions.

Explain why this helps:

> It checks that the forward and derivative calculations used by the attacks are consistent across circuit backends.

Precision:

- Six proxy flips do not mean six confirmed hardware expected-label flips. The original hardware confirmation count remains **two**.
- The circuit backend is independent; the classical encoder, head and certificate routines are shared.
- Matched initialization produces nearly identical PGD endpoints. This is an implementation check, not a different attack algorithm or evidence of global optimality.
- The larger endpoint export covers 11/12 cases; the six-candidate gradient audit is a separate complete check at its twelve stated locations.
- No GPU speedup or hardware-gradient measurement is claimed.

## 4. Controlled correlation test — 90 seconds

Question: **Does the product pre-state assumption actually affect validity?**

> We built a four-qubit control with tunable correlations before the input rotations and an analytically known nearest boundary. This lets us compare the certificate with a known answer. At maximal correlation, the general-state radius is 0.109335 and the true radius is 0.110001. Incorrectly applying the product-state formula gives 0.218669, crossing the actual boundary. Across 41 settings, the misapplied product expression overstates the radius at 27; the general expression does so at none.

Point to the figure:

> The counterexample sits inside the incorrect product-state ball and outside the valid general-state ball. This makes the cost of the state assumption visible and explains why general-state sensitivity is our primary hardware choice.

Precision:

- These are correlations **before** encoding. Entangling gates in the fixed post-encoding ansatz do not themselves violate the product pre-state condition.
- This is a constructed analytic/simulator control. It does not measure the prevalence of pre-encoding correlations on Marrakesh.

## 5. Same-shot margin refinement — 90 seconds

Question: **Can we improve the certificate without changing the model or collecting more hardware data?**

> The original analysis bounds the whole feature vector coordinate by coordinate, then converts that bound into a binary-margin guarantee. Because the Z coordinates come from the same bitstrings, we can instead bound the binary margin directly. With the same 4096-shot observations, general-state sensitivity and confidence allocation, ACR increases by 8.35% on MNIST and 4.91% on Fashion. ACR here averages over all certification points, assigning zero to clean-misclassified points.

Explain why this helps:

> This is a quantitative improvement in certification efficiency. The classifier and observations are unchanged; the analysis extracts a tighter guarantee from them.

Precision:

- Existing clipped-zero radii stay zero; no newly positive points are inferred from missing unclipped margins.
- Confidence is per clean/future-query certificate, not familywise across all 120 observations.
- Existing stress queries are not relabeled as new tests at the enlarged boundaries.
- Backup slide 10 explains the derived 2444 future-shot budget. It is analytically sufficient, not an executed 40.3% hardware saving.

## 6. Reading the certified ball — 90 seconds

Question: **What is guaranteed, and where does the found attack fit?**

> This is one original MNIST example. The left panel shows a local section of the certified neighborhood. The solid circle uses the general-state bound; the dashed companion is twice as large under the product pre-state assumption. The middle panel puts the certified lower bound and confirmed attack on the full distance scale: approximately 0.0467 and 0.9900 in PCA space. The nearest expected-device boundary remains unknown inside that bracket. The right panel shows why the original attack is statistically confirmed: the clean margin interval is positive and the attacked interval is negative.

Explain why this helps:

> The figure separates a guarantee from evidence of failure. It avoids drawing an unsupported exact decision boundary for the trained hardware model.

Precision:

- The certificate protects the strict interior.
- The endpoint/lower-bound ratio, about 21.2, is not a measured true-radius/certificate ratio.
- The example was deliberately selected by a boundary-seeking procedure; it is not population tightness.
- Confidence is nominal per pre-specified clean/attack pair under stationarity, not 99% after selection or familywise across candidates.

## 7. Pixel-space running examples — 75 seconds

Question: **What do the abstract distances mean for an image?**

> The rows follow the original image, a point inside the certified pixel ball, a bounded-pixel realization of the archived attack, and the actual pixel changes. We reconstructed the unwhitened PCA map, validated it against the archived inputs, and charged numerical mismatch in the bounds and confirmations. This connects the radius and the attack to an image the reader can inspect.

For the MNIST example:

> The feasible pixel attack has distance about 1.275, while its archived PCA distance is 0.990. Those distances differ because projection changes norms. The point inside the certified pixel ball remains within its expected-device guarantee under the stated assumptions.

Precision:

- The device was originally queried at the archived PCA inputs. These are feasible pixel realizations of those endpoints, not new QPU confirmations.
- The preprocessing map is reconstructed, not claimed byte-identical to the original fitted object.
- The pictures are neither certified minimum-norm attacks nor a perceptual-robustness guarantee.
- The original hardware expected-label confirmation count stays two.

## 8. Manuscript changes and requested review — 45 seconds

> We removed repeated hardware headlines and circuit-audit discussion, combined the replay account, moved the secondary direct-model mode to the appendix, and shortened the conclusion. Relative to the previous ACM source, the main text is 21.7% shorter, the hardware section 34.3% shorter, and the full paper 16.9% shorter. The formal results, proofs and ten tables remain. We restored the visible execution identifiers and made data availability and missing evidence explicit.

Close with the review request:

> The PI review should now focus on Theorem 1 and Corollary 2, the physical assumptions behind the deployed sensitivity, and the confidence interpretation for selected attacks. The new results strengthen evaluation and interpretation while leaving the remaining conservatism visible.

Use word counts from the same TeXcount settings; do not compare IEEE and ACM page counts as a measure of content reduction.

## Backup answers

**Did the model become more robust?** The models did not change. The refinement increases what we can certify from the same observations; complementary attacks can tighten found-counterexample upper bounds.

**Have we found the true radius for every image?** No. The exact boundary is known only in the constructed correlation control. Trained-model searches supply upper bounds when a counterexample is found.

**Does CUDA-Q validate the hardware assumptions?** No. Its exact forward/gradient audit checks numerical implementation consistency. Input-independent physical noise, independent shots and stationarity remain explicit assumptions or require an independently justified drift envelope.

**Did we validate Fez and Torino on real hardware?** Those results use calibration-derived noise-model simulations. Marrakesh remains the real-device backend in the paper.

**Does 0/104 prove physical robustness or coverage?** It is an in-radius stress diagnostic with clustered queries, not 104 independent model replications or a proof of the physical assumptions. One query starts from a clean misclassification, so 103 are also clean-correct tests.

**What is still missing?** The original Fashion seed 2 affine-proxy checkpoint/export; original timing-run environment identifiers; and raw ISA/Stage 1–2 dashboard usage records. Repository access is restricted. These limitations remain explicit.

**What happened in the week replay?** All expected clean labels were reconfirmed and the shifts lay inside the simultaneous band. The original MNIST attack was sampled again but not statistically reconfirmed at the replay budget. The diagnostic does not establish a uniform temporal-drift bound.
