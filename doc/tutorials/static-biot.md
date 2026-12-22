# Quasi-static Biot consolidation

`static_biot` solves small-strain consolidation on a two- or three-dimensional domain. It uses displacement $u$, total pressure $p_T$, and pore pressure $p$. The total pressure is positive in compression. The mixed displacement and total pressure pair handles small drained bulk compliance, including zero compliance when the mechanical boundary conditions fix the pressure reference or a gauge is supplied.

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
