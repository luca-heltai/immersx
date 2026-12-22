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
has inertia. Viscous stresses and Darcy flow dissipate energy. The movie uses
Crank–Nicolson with a time step of $0.01$.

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

## Follow the energy balance

The shaded interval marks the applied load. After $t=0.16$ the total work
stays constant. The kinetic and elastic energies continue to exchange as
the wave reflects. Fluid storage and bulk compression account for the two
smaller curves. The lower panel adds the energy still in the system to
the energy lost through viscosity and Darcy flow since $t=0$.

![Energy components and cumulative work and losses in the two-material pulse](../_static/dynamic-biot/energy.svg)

At $t=1.5$ the load has done $108.46\times10^{-6}$ units of work.
The solid and fluid retain $26.63\times10^{-6}$. Viscosity accounts for
$44.22\times10^{-6}$ and Darcy flow for $39.28\times10^{-6}$. The small
gap between the top of the stack and the work curve comes from testing
the volume constraint in the total-pressure space.

For each accepted step the CSV records the change in energy through the
endpoint values of `energy`. The loss and work columns already contain
integrals over that step. With $D_n$ the sum of viscous, bulk, Darcy and
algorithmic losses and $W_n$ the sum of external work and work due to
changes in spring stiffness, the discrete balance reads

$$
R_n = E_n-E_{n-1} + D_n - W_n + P_n.
$$

Here $P_n$ is `projection_work`. The divergence of the displacement
generally lies outside the total-pressure space. The mixed equations
therefore give a different volumetric work from integrating the pointwise
bulk energy change and bulk dissipation. Their signed difference is $P_n$.
For this pulse its cumulative value is $-1.67\times10^{-6}$.
The upper panel compares the two contributions before cancellation.
The lower panel shows `energy_defect` on a much finer scale.

![Per-step energy imbalance, projection work and the remaining discrete defect](../_static/dynamic-biot/energy-defect.svg)

The largest absolute $R_n$ in this four-rank run was $1.54\times10^{-14}$
or less. The largest absolute `mass_defect` was below $5.7\times10^{-13}$.
Mass balance compares the change in `fluid_content` with `net_influx`.
Both balances include reactions on prescribed boundaries, including flow
through the drain. Crank–Nicolson has zero `algorithmic_loss`. Backward
Euler adds a nonnegative contribution from the increments of the fields.

The pulse input enables `Write balances` under `Dynamic Biot`. To regenerate
both figures from the same run, use NumPy, Matplotlib and the
{download}`plotting script <../../tutorials/dynamic_biot/plot_balances.py>`.

~~~bash
python3 tutorials/dynamic_biot/plot_balances.py \
  build/biot-wave/pulse_balances.csv build/pulse-plots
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

The dynamic finite element contains $(u,v,p_T,p)$. Displacement and
velocity have the same polynomial degree and matching DoFs. Both pressures
use a degree one lower. Each displacement DoF supplies the equation
$\dot u_i-v_i=0$. On a prescribed boundary $u_i=g_i(t)$ replaces the
momentum equation. The integrator determines the velocity there from
the same kinematic equation as in the interior.

The standalone application uses `ThetaMethodAdapter`. At each endpoint
it solves $F(t_n,y_n,\dot y_n)=0$ with

$$
\dot y_n=\frac{y_n-y_{n-1}}{\theta\Delta t}
          -\frac{1-\theta}{\theta}\dot y_{n-1}.
$$

With consistent initial data, $\theta=1/2$ gives the trapezoidal rule
(Crank–Nicolson for this linear system). The mechanical update coincides
with Newmark at $\beta=1/4$, $\gamma=1/2$. For backward Euler use
$\theta=1$ by setting `Strategy = backward_euler` under
`Dynamic Biot/Fixed step`. The default is `trapezoidal`.
Set `Time/Number of steps` to divide the interval uniformly. A positive
`Fixed step/Number of time steps` overrides that count. With
`Fixed step/Policy = fixed`, `Fixed step/Time step` sets the step length
and the last step ends at the final time.

FGMRES acts on all four fields. In the triangular preconditioner the
kinematic equation eliminates the velocity increment. For a derivative
weight $c$, the displacement operator includes $A+cC+c^2 M$, with elastic
stiffness $A$, viscous stiffness $C$ and solid mass $M$. The inverse
uses a grad-div contribution, an approximate pressure mass inverse and a
Darcy solve. The displacement and Darcy solves use CG with algebraic
multigrid. The adapter supplies $c=1/(\theta\Delta t)$ or IDA's BDF
coefficient.

Set `Density`, `Shear viscosity`, `Fiber viscosity` and `Bulk viscosity` in
each `Material properties` subsection. `Functions/Initial velocity` has one
component per spatial dimension. `Initial solution` and `Exact solution`
retain the order $(u_1,\ldots,u_d,p_T,p)$. Each refinement cycle starts
from the prescribed initial data.

`Fixed initial fields` accepts a comma-separated selection of
`displacement`, `velocity`, `total_pressure` and `pore_pressure`. By default
only `pore_pressure` stays fixed. Initialization projects the free fields
onto the volume and algebraic fluid constraints with a least-squares solve.
For zero compliance it also imposes the velocity divergence constraint.
Mass solves determine the initial free acceleration and pressure rate.
One-sided differences supply initial derivatives of moving boundary data.
Inconsistent locked data or a failed projection stop the solve.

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

Read the four fields through the handle, for example
`adapter.field(y, fields.fields().velocity)`. Candidate residuals and
Jacobians leave the problem's accepted state unchanged. To use the same
composition with fixed steps, include `immersx/core/theta_method_adapter.h`,
use `ThetaMethodAdapter` with the same template arguments and pass
`*parameters.fixed_step` in place of `controls`. Set a positive
`Number of time steps` or select a fixed step length before calling
`solve`. Add other contributors before creating the state vectors.

The contributor registers $F=A(t)y+M\dot y-f(t)$ and exposes both partial
derivatives separately. The adapter forms the Newton matrix. Total
pressure is algebraic. The pore-pressure rate enters through storage.
IDA uses `Time interval` and `IDA` parameters. With a moving displacement
trace, changes of BDF step size affect the velocity obtained by discrete
differentiation. Check convergence of the pressure as well as displacement
when choosing a maximum step size.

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
the time step with the default scheme gives second-order convergence for
all three fields.
