PR: #552

- Add a distributed four-field Biot solver for solid inertia, anisotropic Kelvin–Voigt damping and Darcy flow. Use `ThetaMethodAdapter` for Crank–Nicolson or backward Euler and `IDAAdapter` for adaptive steps. Select which initial fields stay fixed and record energy and fluid mass balances. The tutorial includes a two-material pulse, a movie, energy plots and five manufactured solutions.
