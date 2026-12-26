PR: #560

- Add a distributed four-field Biot solver for solid inertia, anisotropic Kelvin–Voigt damping and Darcy flow. Use `ThetaMethodAdapter` for Crank–Nicolson or backward Euler and `IDAAdapter` for adaptive steps. Select which initial fields stay fixed and record energy and fluid mass balances. The tutorial includes a two-material pulse, a movie, energy plots and five manufactured solutions.
- Select `ThetaMethodAdapter` in the parameter file for elastodynamics, MetricFlowX or the coupled vessel and solid. Choose trapezoidal integration or backward Euler and set absolute and relative tolerances separately for the linear and Newton solves. The existing integrators remain the defaults.
