PR: #531

- Retain the best finite true-residual solution during MUMPS iterative refinement and Krylov recovery, then continue recovery from that solution when a correction worsens the residual.
