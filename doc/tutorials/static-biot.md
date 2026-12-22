# Quasi-static Biot consolidation

`static_biot` solves small-strain consolidation on a two- or three-dimensional domain. It uses displacement $u$, total pressure $p_T$, and pore pressure $p$. The total pressure is positive in compression. The mixed displacement and total pressure pair handles small drained bulk compliance, including zero compliance when the mechanical boundary conditions fix the pressure reference or a gauge is supplied.

## Inject fluid into two anisotropic materials

A short fluid pulse enters an initially unpressurized, saturated square. Two
nearly incompressible materials meet at $x=0.5$. The solid is clamped along
the exterior. The right edge is drained at $p=0$, and the other edges are
sealed. A smooth source centered at $(0.22,0.36)$ injects fluid until
$t=0.45$. The simulation continues to $t=2$ so that the fluid can redistribute
and drain. The coordinates, time, and coefficients are dimensionless.

| Material | Region | Shear modulus $\mu$ | Fiber modulus $\gamma$ | Hydraulic axis | $K_\parallel$ | $K_\perp$ | $c_0$ |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 10 | Left | 1 | 1 | $+45^\circ$ | 0.1 | 0.003 | 0.2 |
| 20 | Right | 2.5 | 4 | $-45^\circ$ | 0.04 | 0.004 | 0.3 |

The fiber and hydraulic axes coincide in each material in this example. Both
materials have drained bulk compliance $\chi=0.005$ and scalar Biot coefficient
$\alpha=0.85$. Injection raises the pore pressure and loads the solid through
the Biot coupling, allowing local deformation within the clamped boundary.
Darcy flux $\boldsymbol q=-\mathcal K\nabla p$ responds more strongly to
pressure gradients along the hydraulic axis. The region of elevated pressure
elongates along the rising diagonal in material 10. As it spreads into
material 20, the contours turn toward the falling diagonal. The right edge
remains at zero pressure as the pulse dissipates.

The movie compares the two simulations on a shared pore-pressure scale.
The vertical line marks the material interface. The control uses
$\mathcal K=\sqrt{K_\parallel K_\perp}\,I$ in each material, which preserves
the determinant of the 2D mobility tensor. The elastic tensors, storage,
source, and boundary conditions are the same in both runs. In the control
the pressure spreads more evenly around the source and still feels the
material interface and the drain.

~~~{raw} html
<video controls playsinline preload="metadata" width="1120" style="max-width: 100%; height: auto;"
       poster="../_static/static-biot/anisotropic-injection.png"
       aria-label="Pore pressure during fluid injection and drainage, with anisotropic and isotropic mobility">
  <source src="../_static/static-biot/anisotropic-injection.mp4" type="video/mp4">
</video>
~~~

[Download the MP4](../_static/static-biot/anisotropic-injection.mp4).

### Run the simulations and regenerate the movie

Run both parameter files from a configured build. The template for the
isotropic run includes the anisotropic case and overrides the two mobility
eigenvalues in each material.

~~~bash
cmake --build build --target static_biot
mpirun -np 4 build/static_biot build/tutorials/static_biot/anisotropic_injection.prm
mpirun -np 4 build/static_biot build/tutorials/static_biot/isotropic_injection.prm
~~~

Both runs save 81 states in `build/biot-injection`. The two indexes
`anisotropic.pvd` and `isotropic.pvd` reference the corresponding VTU files.
With `Write VTU = true`, a positive `Output every n steps` writes every
$n$th step as well as the initial and final states. Each refinement cycle
has its own series. The default value of zero writes one final VTU per cycle.

Open {download}`anisotropic_injection.pvsm <../../tutorials/static_biot/anisotropic_injection.pvsm>`
with **File → Load State** in ParaView. Select **Search files under specified
directory** and point ParaView to `build/biot-injection`. Use **File → Save
Animation** to export the scene.

For a command-line export, keep the state and
{download}`render_anisotropic_injection.py <../../tutorials/static_biot/render_anisotropic_injection.py>`
in the same directory. To reproduce the embedded video at 12 frames per
second, export PNGs with ParaView 6.1 and encode them with FFmpeg.

~~~bash
pvpython --force-offscreen-rendering tutorials/static_biot/render_anisotropic_injection.py \
  build/biot-injection build/biot-frames
ffmpeg -framerate 12 -i build/biot-frames/frame.%04d.png \
  -c:v libx264 -crf 18 -pix_fmt yuv420p -movflags +faststart build/anisotropic-injection.mp4
~~~

## Run a convergence study

Build the application and pass it a generated parameter file. There is also a `static_biot_debug` target in Debug builds.

```bash
cmake --build build --target static_biot
mpirun -np 2 build/static_biot build/tutorials/static_biot/spatial_mms.prm
ctest --test-dir build -R '^ImmersX\.StaticBiot\.' --output-on-failure
```

The example writes a convergence CSV with field errors, refinement rates, maximum Krylov iterations per cycle, and elapsed time. All functions and refinement choices are specified in the input. The supplied files exercise the following cases.

| Parameter file | Verification |
| --- | --- |
| `spatial_mms.prm` | Near incompressibility, rotated elastic and hydraulic axes, mixed mechanical and Darcy boundary conditions |
| `temporal_mms.prm` | First-order convergence in time with a spatially constant pressure driven by an exponential source |
| `incompressible_3d_mms.prm` | Zero drained bulk compliance in 3D with deviatoric Biot coupling |
| `simplex_mms.prm` | A tetrahedral polynomial patch test with nonzero dilation and time-dependent boundary data |
| `material_interface_mms.prm` | A jump in shear modulus, storage, and mobility, with a piecewise source and a Robin boundary |

`Refinement/Refine = space` doubles the spatial resolution on each cycle, with the original time step. For fully distributed meshes, each level is prepared and partitioned through the Domain. `Refinement/Refine = time` doubles the number of steps and keeps the mesh fixed. The error section enables errors against the exact solution and can require minimum final L2 rates. Zero disables the corresponding rate or error check. The error section also accepts maximum final L2 errors. The initial solution supplies all three fields for computing the initial fluid content. Use data consistent with the initial mechanical equilibrium and the boundary conditions.

For strong scaling, run the generated `scaling.prm` with the Release
executable and vary the number of MPI ranks. This file keeps the 3D mesh,
loads, and time steps fixed. Use the cycle timings and the assembly,
preconditioner, and Krylov sections in the output to compare the runs.

## Set material and boundary data

The `Domain` section supports generated or imported meshes. The default Taylor–Hood pair is Q2/Q1 or P2/P1, and the pore pressure uses the same degree as total pressure. Set `FE degree` to change the displacement degree. Set `Quadrature order` if material or exact data require more integration points.

Under `Material properties`, the `default` subsection supplies the coefficients for cells without a named material. Map mesh material IDs to subsections using entries such as `Material tags by material id = 1: right, 2: left`. Each material can set its shear modulus, bulk compliance, fiber modulus and direction, scalar and deviatoric Biot coefficients, storage, and axial and transverse mobilities. Mobility is intrinsic permeability divided by fluid viscosity. The fiber and hydraulic directions can differ.

In `Functions`, input expressions can use spatial coordinates and time. The exact solution, initial solution and Dirichlet expression list components in the order $(u_1,\ldots,u_d,p_T,p)$. The Dirichlet function uses the displacement entries on `Dirichlet boundary ids` and the pore pressure entry on `Pore pressure boundary ids`. Use the Neumann function for total traction, the Robin functions for traction plus a nonnegative spring coefficient times displacement, and `Outward Darcy flux` for the fluid flux out of the porous body. Unspecified natural data are homogeneous. The mechanical and hydraulic boundary partitions are independent.

Add an ID suffix to override a function, for example `Neumann boundary conditions 1`. The ID must be listed under the corresponding boundary controls. Enter IDs under `Rhs material ids` to override body force or fluid source by material. Use `Fix total pressure` or `Fix pore pressure` to fix a constant nullspace when the corresponding physical problem leaves that pressure undetermined. These options constrain a single degree of freedom to zero. Pure displacement data in the exactly incompressible case must satisfy the prescribed net-volume constraint.

## Mixed form and solver

Let $\chi$ be the drained bulk compliance, $\alpha$ the mean Biot coefficient, $B_D$ the deviatoric Biot tensor, and $\mathcal K$ the mobility. The stress and fluid content are

$$
\sigma = \sigma_D(u)-p_T I-p B_D,\qquad
\zeta = c_0p + \alpha\chi(\alpha p-p_T) +
B_D:\varepsilon_D(u).
$$

For tests $(v,q_T,q)$, the weak equations have the residuals

$$
\begin{aligned}
(\sigma,\varepsilon(v))-F(v) &= 0,\\
-(\operatorname{div}u+\chi(p_T-\alpha p),q_T) &= 0,\\
(\dot\zeta,q)+(\mathcal K\nabla p,\nabla q)-S(q) &= 0.
\end{aligned}
$$

For a unit fiber direction $a$, set $H=\operatorname{dev}(a\otimes a)$.
The deviatoric elastic stress is
$\sigma_D(u)=2\mu\varepsilon_D(u)+\gamma(H:\varepsilon_D(u))H$,
and $B_D$ is the product of `Biot anisotropy` and $H$. For a unit
hydraulic direction $b$, the mobility is
$\mathcal K=K_\perp I+(K_\parallel-K_\perp)b\otimes b$.
The volumetric elastic energy is independent of deviatoric strain.

The application uses backward Euler. Multiplying the conservation row by minus the time step gives a symmetric indefinite linear system. Distributed FGMRES uses a block triangular preconditioner. The displacement and pore-pressure inverses use CG with algebraic multigrid. The total pressure block uses diagonal scaling of a weighted mass matrix. The pressure diffusion uses the same mobility tensor as the weak form. Matrices and multigrid hierarchies are reused at fixed time step for time-independent operators without mechanical Robin terms. The solve checks the residual of the original system before accepting a step. Set the outer tolerances under `Solver/Control` and the inner tolerances and Krylov basis size under `Solver`.
