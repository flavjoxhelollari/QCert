# Proposed organization — for the next author pass

Keep the current nine main sections and all scientific material. The main problem is the ordering inside the framework and hardware sections, not a missing contribution. Do not add experiments to solve a navigation problem.

## Main spine

1. **Introduction:** keep the deployment problem, the two certification routes and the hardware result. On the next editing pass, move detailed shot counts, replay outcomes and processor-simulation details to their existing result sections; the content stays in the paper. Present the contributions in problem → method → evidence order.
2. **Related work:** retain the present section and comparison table. Keep the explicit distinction from known-readout quantum-state certification.
3. **Problem formulation:** four prediction objects → perturbation/query protocol → the two certificate definitions → claim-scope table → metrics and PCA pullback. This already works. State once that the reference label can differ from ground truth.
4. **Certification framework:** organize around the online guarantee first, then the offline route, as detailed below.
5. **Experimental methodology:** retain the simulator protocol, the point/seed unit and the staged hardware protocol. Put query budgets, candidate selection, confirmation rule and replay design here so readers know the design before seeing results.
6. **Simulation results:** hierarchy → certified versus attacked → analytical ablation and shots → scaling → correlation control. Retain the anchor/noise sweeps in their existing subsection or move that whole subsection beside its appendix figures; do not discard it.
7. **Hardware validation:** organize around the hardware questions, as detailed below.
8. **Limitations:** keep assumptions and experimental limitations distinct. Preserve the incomplete CUDA-Q export, selected-point tightness and one-backend scope.
9. **Conclusion:** retain the result summary. Avoid repeating the full validation chronology; the evidence remains in Sections V–VII.

## Exact moves inside Section IV

| Order | Existing material to place here | Purpose |
|---|---|---|
| IV-A | Encoder and measurement lemmas; constants; pairwise head coefficients | Define the deterministic input-to-margin chain once. |
| IV-B | Finite-shot concentration and per-query budget | State the probabilistic assumptions before the guarantee. |
| IV-C | Assumption 2, sufficient deployed constants, Proposition 3, expected-device lower bound, Theorem 1, Algorithm 1 | Give one uninterrupted online path from assumptions to output. Keep the expected-device lower bound next to the finite-shot radius so the two objects are easy to compare. |
| IV-D | Binary joint-readout refinement | A clear refinement of the immediately preceding guarantee. |
| IV-E | Bounded temporal drift | Present tau after the stationary baseline, not between the proposition and its main theorem. Keep the replay caveat here. |
| IV-F | Offline anchors, regional discrepancy assumption, direct structured-model certificate | Keep the second route in the main text, with its stronger device-information requirements visible. |

Keep Proposition 1 on individual sharpness with the sensitivity lemmas for this pass. If the framework remains too long after proofreading, move the full three-part proposition to the proof appendix and retain its existing qualified main-text explanation. That is an optional move, not a deletion or a stronger tightness claim.

## Exact moves inside Section VII

| Order | Existing material | Reader's question |
|---|---|---|
| VII-A | Submitted-circuit audit and its assumption caveat, then hardware certificate hierarchy and its ACR figure | What was executed, and what can be certified? |
| VII-B | Shared-readout refinement and sufficient-shot-budget pointer | What improves without another QPU run? |
| VII-C | Confirmed attacks, numerical sandwich table and revised balls/bracket figure | How far are the guarantees from confirmed failures? |
| VII-D | Pixel realizations | What do these perturbations look like? |
| VII-E | Short-window and multi-day replay, as adjacent subsections | What persisted, and which confirmation did not persist? |
| VII-F | Calibration-derived processor noise simulations | Does the pattern repeat in declared simulations? |

The ACR hierarchy figure currently appears inside the short-window replay subsection; move that existing figure to the hierarchy subsection. Keep Figure 9 beside its sandwich table. Keep the original two-panel hardware figure for this proofreading edition; deciding whether its second panel is redundant belongs to the later layout pass, not this mathematical correction.

## Appendix grouping

- **A: proofs and exact constructions:** existing proofs plus the explicit correlation-control circuit.
- **B: implementation checks and attack searches:** statevector agreement, parameter-shift gradients, complementary attacks, missing-export scope and environment details.
- **C: hardware records and sensitivity details:** job identifiers, all six candidates, confidence/reuse sensitivity, replay diagnostic and shot-budget derivation.
- **D: supplementary parameter sweeps:** existing alpha/shots, anchors, noise and discrepancy figures.

These are moves of existing blocks. Cross-references should generate the new numbers automatically; do not hard-code figure numbers. Reordering will change figure numbering, which is why it is left separate from the current proofread.
