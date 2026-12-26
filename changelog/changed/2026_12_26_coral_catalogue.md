PR: pending

- Split the ImmersX Coral registrations by domain and document typed
  constructors, method ports, solver selection and parameter-file workflows.
  Expose the native application classes and composable linear, KINSOL, IDA
  and theta adapters, including dynamic Biot and optional MetricFlowX nodes.
  Share the vessel mesh, liver and tissue drivers with the command line.
  Check the original GMRES residual for KINSOL and release IDA work vectors
  on the worker that integrates the graph.
