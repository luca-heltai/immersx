# Dynamic Biot on a cut cylinder

Compare a fitted annular cylinder with two unfitted discretizations on a Cartesian background. The reference domain has inner radius 0.36, outer radius 1 and length 1. Both cut methods use the same polar quadrature of the cylindrical intersection.

The system uses Q2 displacement and velocity and Q1 total and pore pressure. A single backward Euler step of size 1 from zero previous state gives the manufactured resolvent with \(v=u\). See `Exact` for the fields and anisotropic Darcy mobility. Both cylindrical surfaces and both caps carry manufactured traction and flux. `BIOT_AFFINE=1` switches to affine fields for the patch test.

The `ghost` method penalizes jumps of the first and second normal derivatives on interior faces touching a cut cell. The penalty uses the kinematic difference, incremental stress and the two pressure equations. The `aggregate` method extends each basis degree of freedom without interior support from a face-connected interior cell. Both remove degrees of freedom without active support.

Build with a deal.II installation that includes MPI, Trilinos and MUMPS.

~~~bash
cmake -S benchmarks/dynamic_biot_cut_cylinder -B build/cut-biot \
  -DDEAL_II_DIR=/path/to/dealii -DCMAKE_BUILD_TYPE=Release
cmake --build build/cut-biot
mpirun -np 2 build/cut-biot/biot_cut_comparison fitted 8 0 0.05
mpirun -np 2 build/cut-biot/biot_cut_comparison ghost 8 0.01909 0.05
mpirun -np 2 build/cut-biot/biot_cut_comparison aggregate 8 0.01909 0.05
~~~

The arguments select the method, number of background cells per transverse axis, translation in both transverse directions and ghost coefficient. The fitted grid uses four times that cell count around the circumference and half the count along the axis. The mesh remains replicated in this benchmark. MPI partitions the rows and the assembly of cell and face terms.

Each run prints the following columns.

~~~text
method,cells,shift,penalty,ranks,active_dofs,min_volume_fraction,L2_u,L2_v,L2_pT,L2_p,relative_residual,condition_estimate,assembly_s,solve_s
~~~

The condition estimate uses the matrix infinity norm and a lower estimate of the inverse infinity norm from MUMPS solves. It depends on the units and scaling of the four fields. The solve time covers factorization and the first backsolve. The assembly timer starts after quadrature, constraints and sparsity setup. Report costs for this shared-mesh experiment and this solver.
