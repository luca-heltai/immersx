// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_block_field_h
#define immersx_block_field_h

#include <immersx/core/fe_space.h>

namespace ImmersX
{
  template <int dim, int spacedim, typename Extractor>
  Field<dim, spacedim, Extractor>
  make_block_field(
    const FiniteElementSpaceView<dim, spacedim>             &space,
    const FieldId                                            id,
    const std::string                                       &name,
    const Extractor                                         &extractor,
    const dealii::types::global_dof_index                    block_offset,
    const dealii::types::global_dof_index                    block_size,
    const dealii::IndexSet                                  &owned,
    const dealii::IndexSet                                  &relevant,
    std::shared_ptr<const dealii::AffineConstraints<double>> constraints = {})
  {
    using GlobalIndex               = dealii::types::global_dof_index;
    const auto               n_dofs = space.dof_handler().n_dofs();
    std::vector<GlobalIndex> execution_indices(
      n_dofs, std::numeric_limits<GlobalIndex>::max());
    for (GlobalIndex i = 0; i < block_size; ++i)
      execution_indices[block_offset + i] = i;

    if (!constraints)
      {
        dealii::IndexSet mask(n_dofs);
        mask.add_range(block_offset, block_offset + block_size);
        constraints = std::make_shared<dealii::AffineConstraints<double>>(
          space.constraints().get_view(mask));
      }

    return space.field(id, name, extractor)
      .reindexed(
        name, owned, relevant, std::move(execution_indices), constraints);
  }
} // namespace ImmersX
#endif
