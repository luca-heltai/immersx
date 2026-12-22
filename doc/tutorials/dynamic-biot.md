# Dynamic Biot consolidation

A short tangential load launches a wave through two bonded porous materials.
The solid has inertia and Kelvin–Voigt damping. Fluid moves relative to the
solid according to Darcy's law. The [static Biot tutorial](static-biot.md)
describes the field conventions, material tags and boundary partitions shared
by both applications.

## A transverse pulse across a material interface

The unit square starts at rest with zero pore pressure. The left edge receives
an upward traction centered at $y=0.42$. Its amplitude follows
$0.12\sin^2(\pi t/0.16)$ until $t=0.16$ and vanishes thereafter. The spatial
factor is $\exp(-((y-0.42)/0.15)^2)$. The right edge is clamped. The top
edge drains at $p=0$, and the other edges are sealed. All quantities are
dimensionless.

| Coefficient | Left, ID 10 | Right, ID 20 |
| --- | ---: | ---: |
| Density $\rho$ | 1 | 1.5 |
| Shear and fiber moduli $\mu,\gamma$ | 1, 1 | 3, 4 |
| Bulk compliance $\chi$ | 0.01 | 0.005 |
| Shear and fiber viscosities $\eta,\gamma_v$ | 0.001, 0.002 | 0.015, 0.02 |
| Bulk viscosity $\kappa_v$ | 0.08 | 0.4 |
| Fiber and hydraulic axes | $+45^\circ$ | $-45^\circ$ |
| Mobilities $K_\parallel,K_\perp$ | 0.005, 0.001 | 0.01, 0.001 |
| Storage $c_0$ | 0.08 | 0.1 |

~~~{raw} html
<video controls playsinline preload="metadata" width="1120" style="max-width: 100%; height: auto;"
       poster="../_static/dynamic-biot/pulse.png"
       aria-label="Vertical solid velocity and pore pressure after a transverse load on two bonded porous materials">
  <source src="../_static/dynamic-biot/pulse.mp4" type="video/mp4">
</video>
~~~

[Download the movie](../_static/dynamic-biot/pulse.mp4).

The left panel shows vertical velocity and the right panel shows pore
pressure. Red denotes positive values and blue denotes negative values.
The color scales stay fixed throughout the movie and emphasize values near
zero. The thin line at $x=0.5$ marks the material interface.

Pause at $t=0.34$. The upward-moving region has separated from the loaded
edge, where part of the solid is already moving downward. The pressure
also changes sign. Both volumetric strain and shear along the fibers affect
fluid content through $\alpha=0.85$ and the deviatoric Biot coefficient
$0.3$. The pulse encounters a stiffer, more viscous material and reflects
from the clamped end. Motion continues after unloading because the skeleton
has inertia. Viscous stresses and Darcy flow dissipate energy. Backward Euler
also damps the motion, so refine the time step before estimating physical
attenuation from the traces.

### Reproduce the movie

CMake expands the {download}`pulse parameter template <../../tutorials/dynamic_biot/pulse.prm.in>`
into the input used below.

~~~bash
cmake --build build --target dynamic_biot
mpirun -np 4 build/dynamic_biot build/tutorials/dynamic_biot/pulse.prm
~~~

Open {download}`pulse.pvsm <../../tutorials/dynamic_biot/pulse.pvsm>` in
ParaView 6.1 with **File → Load State**. Choose **Search files under
specified directory** and select `build/biot-wave`. The state reads
`pulse.pvd`, which references 151 VTU files from $t=0$ to $1.5$ at intervals
of $0.01$. The two views share the same reader and simulation clock.

For a batch export, keep {download}`render_pulse.py <../../tutorials/dynamic_biot/render_pulse.py>`
next to `pulse.pvsm`. Use a new directory for the frames.

~~~bash
pvpython --force-offscreen-rendering tutorials/dynamic_biot/render_pulse.py \
  build/biot-wave build/pulse-frames
ffmpeg -framerate 15 -i build/pulse-frames/frame.%04d.png \
  -c:v libx264 -crf 17 -pix_fmt yuv420p -movflags +faststart build/pulse.mp4
~~~

## Equations and time integration

Write $v=\dot u$, $E(w)=\operatorname{dev}\varepsilon(w)$ and
$H=\operatorname{dev}(a\otimes a)$ for unit fiber direction $a$. The stress
and fluid content are

$$
\begin{aligned}
\sigma &= 2\mu E(u)+\gamma(H:E(u))H
         +2\eta E(v)+\gamma_v(H:E(v))H-p_T I-p B_D,\\
\zeta &= c_0p+\alpha\operatorname{div}u+B_D:E(u).
\end{aligned}
$$

With $B_D$ equal to `Biot anisotropy` times $H$, the weak equations for
test functions $w,z,r$ are

$$
\begin{aligned}
(\rho\dot v,w)+(\sigma,\varepsilon(w)) &= F(w),\\
(\operatorname{div}u+\chi\kappa_v\operatorname{div}v+
  \chi(p_T-\alpha p),z)&=0,\\
(c_0\dot p+\alpha\operatorname{div}v+B_D:E(v),r)+
(\mathcal K\nabla p,\nabla r)&=S(r).
\end{aligned}
$$

Here $F$ includes body force and boundary traction, and $S$ includes the
source minus outward flux. A Robin spring contributes its stiffness to the
left side of the momentum balance. For finite bulk viscosity, setting
$\chi=0$ enforces incompressibility. A fully clamped incompressible solid
requires a total-pressure gauge.

The standalone solver uses the same mixed finite element as `static_biot`.
At each step it substitutes $v_n=(u_n-u_{n-1})/\Delta t$ and
$\dot v_n=(v_n-v_{n-1})/\Delta t$ in the equations. The volume row is
divided by $1+\chi\kappa_v/\Delta t$. The mass balance uses the increment
of $\zeta$ directly. The three-block FGMRES solve includes inertia and viscous
stiffness in the displacement preconditioner. The accepted velocity is
written to the `velocity` array.

Set `Density`, `Shear viscosity`, `Fiber viscosity` and `Bulk viscosity` in
each `Material properties` subsection. `Functions/Initial velocity` has one
component per spatial dimension. `Initial solution` and `Exact solution`
retain the order $(u_1,\ldots,u_d,p_T,p)$. Each refinement cycle starts
from the prescribed initial data.

## Use the IDA adapter

Include `immersx/physics/dynamic_biot_semidiscrete.h` and
`immersx/core/sundials_ida_adapter.h` in a SUNDIALS build. With the
ImmersX namespace in scope, the following example registers the problem
with an adapter. Set the interval start to the same initial time as the
problem.

~~~cpp
DynamicBiotParameters<2> parameters;
TimeIntervalParameters interval;
IDAParameters controls;
initialize_parameters(input);
DynamicBiotProblem<2> problem(parameters);
problem.initialize();

using Adapter = IDAAdapter<ImmersXLA::MPI::Vector, ImmersXLA::MPI::BlockVector>;
Adapter adapter(interval, controls, MPI_COMM_WORLD);
const auto fields = adapter.add(problem, "biot");
auto y = adapter.make_state();
auto y_dot = adapter.make_state();
initialize_dynamic_biot_adapter_state(adapter, fields, problem, y, y_dot);
adapter.solve(y, y_dot);
~~~

The adapter exposes `displacement`, `velocity`, `total_pressure` and
`pore_pressure`. Velocity uses the displacement space. Free kinematic rows
enforce $\dot u-v=0$. Provide the time derivative of prescribed displacement
as `Functions/Velocity boundary` or its boundary-ID override. The initial
velocity supplies $\dot u$. The helper initializes the remaining rates to
zero. For nonstationary initial data, supply consistent acceleration and
pressure rates or configure IDA's initial correction. Read accepted fields
through `adapter.field(y, fields.fields().velocity)` and its counterparts.

At a candidate time the contributor evaluates $F=A(t)y+M\dot y-f(t)$ and
registers $A=\partial_y F$ and $M=\partial_{\dot y}F$ separately. The
adapter forms the Newton matrix. Boundary equations are algebraic. The
total pressure has no time derivative, and the pore-pressure rate enters
through storage. The standalone `Time/Number of steps` controls backward
Euler. IDA uses `Time interval` and `IDA` parameters.

## Verify the discretization

~~~bash
mpirun -np 2 build/dynamic_biot build/tutorials/dynamic_biot/temporal_mms.prm
ctest --test-dir build -R '^ImmersX\.DynamicBiot\.' --output-on-failure
~~~

| Input | Check |
| --- | --- |
| `spatial_mms.prm` | Rotated axes, small compliance, viscous traction and prescribed Darcy flux |
| `temporal_mms.prm` | Exponential motion with nonzero acceleration, initial velocity and all three viscosities |
| `incompressible_3d_mms.prm` | Zero bulk compliance and deviatoric Biot coupling |
| `material_interface_mms.prm` | Discontinuous shear strain, continuous traction, per-material sources and a Robin spring |
| `simplex_mms.prm` | Tetrahedral dilation with a viscous shift in total pressure |

The CSV reports errors and refinement rates for the three primary fields.
In the temporal test the exact solution is affine in space. Refining only
the time step gives first-order convergence for all three fields.
