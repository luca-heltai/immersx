# MetricFlowX and dynamic Biot

A pulse at the inlet deforms an immersed cylindrical vessel. Its radial motion
loads a saturated tissue with inertia, Kelvin–Voigt damping and anisotropic
Darcy flow. The tissue supports four fields $u,v,p_T,p$, as in the
[dynamic Biot tutorial](dynamic-biot.md).

## Run the cylinder

Build with a compatible MetricFlowX package and SUNDIALS.

~~~bash
cmake --build build --target metric_flow_x_dynamic_biot
mpirun -np 2 build/metric_flow_x_dynamic_biot \
  build/tutorials/metric_flow_x_dynamic_biot/immersed_cylinder.prm
~~~

The {download}`input template <../../tutorials/metric_flow_x_dynamic_biot/immersed_cylinder.prm.in>`
selects Crank–Nicolson under `MetricFlowSystem<1, 3>/Fixed step`. With
`Use theta method = false` the adapter uses IDA. Set the time interval
under `MetricFlowSystem<1, 3>/IDA parameters`.

The tissue output folder contains the PVD series with displacement, velocity,
total pressure and pore pressure. The flow output folder contains the native
diagnostic CSV files.

## Coupling equations

The line multiplier imposes the reference-surface area variation

$$
A-A_0 = \int_{\partial D_0} u\cdot n\,d\ell_0.
$$

On a circular section this pairs the mean radial displacement with
$(A-A_0)/(2\pi R_0)$. The transpose pairing applies the reaction in the
Biot momentum row. MetricFlowX receives minus the multiplier as additional
pressure, as in the [elastodynamics formulation](metric-flow-x-elastodynamics-coupling.md).
The extended Biot mesh includes the fictitious material inside the cylinder.
The wall in this example is impermeable. Changes in tissue pressure come from
the deformation of the skeleton and Darcy flow within the tissue.

## Enable filtration in the immersed wall

The {download}`permeable input <../../tutorials/metric_flow_x_dynamic_biot/permeable_cylinder.prm.in>`
sets `Wall hydraulic conductivity` under `MetricFlowX Biot coupling`.
The signed volume lost per unit vessel length is

$$
\psi = 2\pi R_0 L_p \left(p_{\mathrm{blood}}
       - \langle p_{\mathrm{pore}}\rangle_{\partial D_0} - \Delta\pi\right).
$$

`Oncotic pressure difference` sets the effective $\Delta\pi$ and defaults to
zero. A negative $\psi$ denotes fluid entering the vessel. The native flow
quadrature integrates $\psi$, and the transpose of the circumference transfer
distributes that same flux to the tissue. `Wall exchange momentum` selects
`zero_axial_momentum` or `mean_velocity` in the MetricFlowX section. The
first choice keeps the conservative axial momentum equation free of an
explicit exchange source. The second transports axial momentum at the local
mean velocity. The tissue output folder contains `wall_exchange.csv` with
the two assembled exchange rates at accepted output times. The permeable
examples seal the outer pore boundary so that a constant pressure test checks
exchange conservation. With prescribed outer pore pressures, the diagnostic
sum excludes rows eliminated by the pressure constraints. A full volume
balance in that case also needs the boundary reaction flux.

## Exclude the immersed lumen

The {download}`cut cylinder input <../../tutorials/metric_flow_x_dynamic_biot/cut_cylinder.prm.in>`
sets `Tissue domain = exclude_lumen`. It keeps the reference circumference
and removes the cylinder from the Biot volume quadrature. `Ghost penalty`
sets the multiplier on jumps of normal derivatives on faces next to the cut.
The Biot preconditioner uses the stabilized volume and face terms. The wall
Schur preconditioner uses the grouped Biot inverse and the native flow inverse.

This option uses a constant-radius vessel parallel to the $x$ axis through a
Cartesian Q2/Q1 tissue mesh without hanging nodes. The cut end faces support
strong conditions or homogeneous natural conditions. The
{download}`permeable cut input <../../tutorials/metric_flow_x_dynamic_biot/cut_permeable_cylinder.prm.in>`
enables filtration in this geometry.

## Resolve the lumen surface

The {download}`resolved cylinder input <../../tutorials/metric_flow_x_dynamic_biot/resolved_cylinder.prm.in>`
sets `Tissue domain = resolved_lumen` and uses an annular mesh whose inner
boundary is the physical lumen. Its axis lies along $z$. The input specifies
the radius, length, axial control volumes and inner boundary id under
`Resolved lumen`. The reference areas are computed from the meshed lumen.

The mixed vessel uses cell area and blood pressure with discharge on axial
faces. The independent blood pressure loads the solid. A surface flux
multiplier enforces pressure continuity in the pore-pressure trace space and
its integral over each axial segment enters the two mass balances with
opposite signs. The resolved lumen uses the 3D wall equations for compliance.

The example uses a three-element RCR outlet. The
{download}`prescribed-pressure input <../../tutorials/metric_flow_x_dynamic_biot/resolved_pressure_cylinder.prm.in>`
sets all three RCR coefficients to zero and uses `Terminal pressure` as
the pressure at the outlet. `resolved_balance.csv` records vessel volume,
boundary discharges, wall exchange and the volume balance defect.

The permeable and resolved models require the corresponding interfaces from
[MetricFlowX PR #128](https://github.com/luca-heltai/metric-flow-x/pull/128).
