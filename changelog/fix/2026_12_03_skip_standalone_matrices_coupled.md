PR: pending

- Skip duplicate homogeneous stiffness and damping matrix assembly in the coupled IDA path. The full coupled operators and homogeneous mass matrix for initial acceleration remain available; the standalone time integrator keeps its default behavior.
