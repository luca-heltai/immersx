PR: #552

- Add the distributed `dynamic_biot` application for solid inertia and Kelvin–Voigt damping in the three-field Biot model. Set density and shear, fiber and bulk viscosities by material ID and prescribe the initial velocity. The ParaView series includes solid velocity. Register `DynamicBiotProblem` directly with `IDAAdapter` for adaptive integration. The tutorial includes a two-material pulse, a ParaView state and five manufactured solutions.
