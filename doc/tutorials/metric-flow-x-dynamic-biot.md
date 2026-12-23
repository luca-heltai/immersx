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
