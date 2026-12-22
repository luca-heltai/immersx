// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <deal.II/base/mpi.h>

#include <immersx/io/utils.h>
#include <immersx/physics/dynamic_biot.h>

#include <iostream>

namespace
{
  template <int dim>
  void
  run(const std::string &input)
  {
    ImmersX::DynamicBiotParameters<dim> parameters("/Dynamic Biot/");
    ImmersX::initialize_parameters(input);
    ImmersX::DynamicBiotProblem<dim> problem(parameters);
    problem.run();
  }
} // namespace

int
main(int argc, char **argv)
{
  try
    {
      dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
      const std::string input      = argc > 1 ? argv[1] : "parameters.prm";
      const auto        dimensions = ImmersX::get_dimension_parameters(input);

      if (dimensions.dimension == 2 && dimensions.space_dimension == 2)
        run<2>(input);
      else if (dimensions.dimension == 3 && dimensions.space_dimension == 3)
        run<3>(input);
      else
        ImmersX::throw_unsupported_dimension_combination(dimensions);
    }
  catch (const std::exception &exception)
    {
      std::cerr << exception.what() << std::endl;
      return 1;
    }
  return 0;
}
