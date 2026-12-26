// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_vascularization_liver_h
#define immersx_vascularization_liver_h

#include <memory>
#include <string>

namespace ImmersX::Vascularization
{
  /** Prepare a liver mesh and grow vascular trees using the native Liver
   * parameter file. Paths are relative to that file. Construct on all ranks
   * after MPI initialization and run once with a new output directory.
   */
  class LiverVascular
  {
  public:
    explicit LiverVascular(const std::string &parameter_file);
    ~LiverVascular();
    /** Return 0 on completion, 2 at a monitoring deadline and 1 for
     * another controlled stop. Invalid inputs and failed growth throw.
     */
    int
    run();

  private:
    struct Settings;
    std::unique_ptr<Settings> settings_;
  };
} // namespace ImmersX::Vascularization
#endif
