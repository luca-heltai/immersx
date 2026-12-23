PR: #550

- Add the distributed `static_biot` application for quasi-static Biot consolidation with displacement, total pressure, and pore pressure. Configure anisotropic material properties by region and run space and time convergence studies from parameter files. The material API uses `dealii::Tensor<1, dim>` for the fiber and hydraulic directions. Custom parameter sections follow the scoping rules of `ParameterAcceptor`.
- Set `Output every n steps` to write the initial, sampled, and final states of each refinement cycle as a ParaView time series.
- Add a two-material injection tutorial comparing anisotropic and isotropic Darcy mobility, with a movie and a ParaView state to reproduce it.
