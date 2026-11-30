# Certification methods

QCert assumes an affine-tanh classical front end, one layer of local Pauli input rotations, a fixed post-encoding channel, joint Pauli-Z readout and a linear head. The original experiment package also implements simulator-only and offline transfer variants.

| Method | Manuscript | Description |
| --- | --- | --- |
| Global vector | Proposition 3 | Vector Hoeffding penalties and global sensitivity |
| Global margin | Corollary 4, multiclass extension | Pairwise margin concentration from joint readout |
| Local vector | Corollary 5 | Bound the front-end Jacobian on the proposed ball |
| Local margin | Corollaries 4 and 5 | Combine both refinements |

The new `qtcert.certify_online` API evaluates the four methods without QPU access. It derives conservative numeric bounds from stored weights and empirical means using interval arithmetic and exact rational spectral verification. It uses a finite caller-supplied radius cap (default 5); it is not a search for an exact decision boundary. All coordinates must be in the model's input space, which is unwhitened PCA space in the paper.

The guarantee bounds the probability of positive issuance and a subsequent sampled label change for each admissible adversary. It requires independent fresh shots and a valid sensitivity bound for the expected device map. With the single-rotation factorization, general state sensitivity covers arbitrary fixed pre-encoding states; the smaller product/separable bound needs additional justification. Temporal drift must be bounded externally. Multiple future queries use a familywise allocation. Margin methods require joint readout. A numerical check cannot establish any of these physical conditions.

The historic scripts retain their original float64 implementation and output conventions; the new API is an independently implemented conservative numerical check, not an assertion that those scripts have already been fully reproduced.
