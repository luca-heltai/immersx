# MetricFlowX and dynamic Biot

A short inflow pulse expands a cylindrical vessel inside a saturated block.
As the vessel recoils, fluid can cross the wall back into the blood even
while blood still moves towards the outlet. Axial pressure gradients drive
blood along the vessel. The pressure jump across the wall drives filtration.

## Follow a pulse through a permeable cylinder

~~~{raw} html
<video controls playsinline preload="metadata" width="1600" style="max-width: 100%; height: auto;"
       poster="../_static/metric-flow-x-dynamic-biot/cylinder.png"
       aria-label="Longitudinal section of a permeable vessel showing radial tissue displacement, pore pressure, midpoint blood velocity and the signed wall exchange rate">
  <source src="../_static/metric-flow-x-dynamic-biot/cylinder.mp4" type="video/mp4">
</video>
~~~

[Download the movie](../_static/metric-flow-x-dynamic-biot/cylinder.mp4)
or open the {download}`ParaView state <../../tutorials/metric_flow_x_dynamic_biot/cylinder.pvsm>`
with the output described below.

The inlet is on the left. A three-element Windkessel (RCR) models the
downstream resistance and compliance on the right. MetricFlowX solves for
the area $A$ and mean axial velocity $U$ along the vessel. The prescribed
inlet flow rate $AU$ rises smoothly from zero to $10$ mL/s at $10$ ms,
returns to zero at $20$ ms and stays there.

The left panels show a longitudinal section through the vessel axis.
The top panel shows the radial component of the tissue displacement,
positive outwards on both sides. The bottom panel shows pore pressure
relative to the initial state. Red means positive and blue means negative.
Both panels magnify the displacement **300 times** while keeping the
colour scales fixed. The gap marks the excluded lumen. The two
curves on the right share a time cursor. The lower curve measures the
net rate of transfer along the whole vessel. Positive values indicate
filtration into the tissue.

- **At 13.5 ms**, blood moves towards the outlet at $29.6$ mm/s at
  mid-vessel. The wall transfers $46.4$ µL/s into the tissue.
- **At 20 ms**, the inlet flow has stopped. The midpoint velocity has
  passed its first peak of $35.9$ mm/s at $17.5$ ms. The net transfer
  into the tissue has fallen to $7.66$ µL/s.
- **At 28 ms**, the midpoint velocity is still positive at $4.18$ mm/s,
  while the tissue returns $66.3$ µL/s to the vessel. The net wall flow
  switched direction between $20.5$ and $21$ ms. The midpoint velocity
  changes sign between $28.5$ and $29$ ms.

### Run the example

Use a deal.II build with SUNDIALS and the wall exchange interface from
[MetricFlowX PR #128](https://github.com/luca-heltai/metric-flow-x/pull/128).
Run these commands from the ImmersX source directory. CMake must find
the compatible MetricFlowX package when it configures `build`.

~~~bash
cmake -S . -B build
cmake --build build --target metric_flow_x_dynamic_biot
mpirun -np 48 build/metric_flow_x_dynamic_biot \
  build/tutorials/metric_flow_x_dynamic_biot/cylinder_pulse.prm
~~~

The {download}`pulse template <../../tutorials/metric_flow_x_dynamic_biot/cylinder_pulse.prm.in>`
extends the permeable cut cylinder described below. CMake expands the
nested inputs and paths. Crank–Nicolson advances the coupled system
over $60$ ms in $120$ steps of $0.5$ ms.

The reference vessel has length $241.37$ mm and radius $9.87$ mm.
It runs along the $x$ axis through a $100$ mm by $100$ mm cross section.
The outer block faces are clamped and sealed. The tissue has shear modulus
$1$ MPa, bulk modulus $100$ MPa and Biot coefficient $0.8$. Its hydraulic
mobility along the vessel is ten times the transverse mobility. The
[dynamic Biot formulation](dynamic-biot.md) uses displacement $u$, velocity
$v$, total pressure $p_T$ and pore pressure $p$. This example sets the
solid viscosities to zero and uses wall hydraulic conductivity
$L_p=10^{-8}$ m/(Pa s) with zero oncotic pressure difference.

The pulse uses four 1D cells. Two uniform refinements in the solid
turn the $6\times5\times5$ background grid into $24\times20\times20$
cells. We used 48 MPI ranks and a relative tolerance of $0.1$ for the
inner Schur solve in the preconditioner. The outer FGMRES stopping
criteria are unchanged. This example takes several hours on a compute
node. For a short check, use the two-step reference case below.

The VTU output samples the tissue at cell vertices.
ParaView cuts the section at $y=0$ and removes $|z|<R_0$ before warping
the two halves. Use the assembled exchange rates for a volume balance.
The coupling evaluates the finite element fields at wall quadrature
points, which need not coincide with the points in the movie.

### Check the exchange

Open `build/test_output/metric-flow-x-dynamic-biot/pulse`. For each time in
`tissue/wall_exchange.csv`, compare `vessel_loss` with `tissue_gain`. Both
record the signed volume per second transferred into the tissue, integrated
along the vessel. Compare with the independent vessel balance in
`flow/mass.csv` at the same time. Its `net_flux` counts inflow minus outflow,
so the sum

$$
\underbrace{\frac{d}{dt}\int A\,ds - \mathrm{net\_flux}}_{\mathrm{imbalance}}
+ \int\psi\,ds
$$

should vanish. The 48-rank run gave a maximum absolute difference of
$2.65\times10^{-23}$ m³/s between the assembled exchange rates and a maximum absolute
value of $2.82\times10^{-18}$ m³/s for this sum.

### Reproduce the movie

In ParaView 6.1 choose **File → Load State**, select `cylinder.pvsm` and
choose **Search files under specified directory**. Point it at the
`pulse` output directory above. Keep both subdirectories in place.
The state reads `tissue/tissue.pvd` and its 121 VTUs, `flow/vessel_probes.csv`
and `tissue/wall_exchange.csv`. Press **Play** to step through the snapshots.

For batch rendering, keep {download}`render_cylinder.py <../../tutorials/metric_flow_x_dynamic_biot/render_cylinder.py>`
beside `cylinder.pvsm` and choose a new directory for the frames.

~~~bash
pvpython --force-offscreen-rendering tutorials/metric_flow_x_dynamic_biot/render_cylinder.py \
  build/test_output/metric-flow-x-dynamic-biot/pulse build/cylinder-frames
ffmpeg -framerate 12 -i build/cylinder-frames/frame.%04d.png \
  -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart build/cylinder.mp4
~~~

## Compare with a sealed vessel

To isolate the effect of permeability, append these settings to a copy
of the generated `cylinder_pulse.prm` and run the copy. The separate
output directories preserve the permeable case.

~~~text
subsection MetricFlowX Biot coupling
  set Wall hydraulic conductivity = 0
end
subsection Dynamic Biot
  set Output directory = build/sealed/tissue
end
subsection MetricFlowSystem<1, 3>
  set Output directory = build/sealed/flow
end
~~~

The sealed wall still transmits radial forces. Pore pressure can change
through compression and Darcy redistribution alone. The code only writes
`wall_exchange.csv` when filtration is active.

## Run the two-step reference case

The short impermeable test uses a smaller inflow and an extended tissue
mesh with a cylindrical outer boundary.

~~~bash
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
In the impermeable reference case, changes in tissue pressure come from
the deformation of the skeleton and Darcy flow within the tissue.

## Enable filtration in the immersed wall

The {download}`permeable input <../../tutorials/metric_flow_x_dynamic_biot/permeable_cylinder.prm.in>`
sets `Wall hydraulic conductivity` under `MetricFlowX Biot coupling`.
The signed volumetric flow rate per unit vessel length is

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
