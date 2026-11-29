PR: pending

- Keep each freshly assembled nonlinear global matrix as its immutable Jacobian snapshot, avoiding a second full sparse-matrix copy. Nonlinear values are still reassembled at each evaluation.
