PR: #527

- Assemble immutable distributed state and rate matrices directly into their Jacobian block, avoiding a full temporary sum and its subsequent copy.
