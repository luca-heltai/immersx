// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <deal.II/base/mpi.h>

#include <immersx/vascularization/liver.h>

#include <iostream>

int
main(int argc, char **argv)
{
  try
    {
      dealii::Utilities::MPI::MPI_InitFinalize init(argc, argv, 1);
      AssertThrow(argc == 2,
                  dealii::ExcMessage("Usage: liver_vascular FILE.prm"));
      ImmersX::Vascularization::LiverVascular problem(argv[1]);
      return problem.run();
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
