// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_dynamic_biot_semidiscrete_h
#define immersx_dynamic_biot_semidiscrete_h

#include <immersx/algebra/local_preconditioner.h>
#include <immersx/core/block_field.h>
#include <immersx/core/contributor.h>
#include <immersx/physics/static_biot.h>

namespace ImmersX
{
  template <int dim>
  struct DynamicBiotFields
  {
    using VectorField = Field<dim, dim, FEValuesExtractors::Vector>;
    using ScalarField = Field<dim, dim, FEValuesExtractors::Scalar>;
    VectorField displacement, velocity;
    ScalarField total_pressure, pore_pressure;
    std::shared_ptr<const FiniteElementSpaceView<dim, dim>> space;
  };

  /** Register F(t,y,ydot) = A(t)y + M ydot - f(t) with the execution adapter.
   */
  template <typename Builder, int dim>
  DynamicBiotFields<dim>
  contribute(Builder &builder, const DynamicBiotProblem<dim> &problem)
  {
    using Problem           = DynamicBiotProblem<dim>;
    using Block             = ImmersXLA::MPI::Vector;
    using Sparse            = ImmersXLA::MPI::SparseMatrix;
    using Factory           = typename Builder::Model::MatrixOperatorFactory;
    const auto &owned       = problem.block_ownership();
    const auto &relevant    = problem.block_relevance();
    const auto &constraints = problem.native_constraints();
    auto        system = std::make_shared<typename Problem::Linearization>();
    problem.update_linearization(problem.time(), *system);
    builder.context_update([&problem, system](const auto &context) {
      problem.update_linearization(context.time(), *system);
    });

    const auto field = [&](const std::string &name,
                           const unsigned int block,
                           const unsigned int row) {
      IndexSet    differential(owned[block].size());
      const auto &mass = system->rate->block(row, row);
      for (const auto i : owned[block])
        if (mass.diag_element(i) > 0.)
          differential.add_index(i);
      differential.compress();
      return builder.field(name, owned[block], relevant[block], differential);
    };
    const std::array<FieldId, 4> ids = {
      {field("displacement", 0, 0),
       field("velocity", 0, 1),
       builder.algebraic_field("total_pressure", owned[1], relevant[1]),
       field("pore_pressure", 2, 3)}};

    // A steady kinematic block or an exactly incompressible volume
    // constraint can have a zero diagonal.
    for (const auto id : ids)
      builder.preconditioner(id, [](const Sparse &matrix, const auto &reinit) {
        unsigned int singular = 0;
        for (const auto index : matrix.locally_owned_range_indices())
          if (matrix.el(index, index) == 0.)
            singular = 1;
        if (Utilities::MPI::max(singular, matrix.get_mpi_communicator()))
          return identity_operator<Block>(reinit);
        return make_local_preconditioner<Block,
                                         Sparse,
                                         ImmersXLA::MPI::PreconditionJacobi>(
          matrix, reinit);
      });

    // Each row lists the nonzero columns of dF/dy. Only the kinematic,
    // momentum and fluid equations also have a diagonal dF/dydot block.
    const std::array<std::vector<unsigned int>, 4> columns = {
      {{0, 1}, {0, 1, 2, 3}, {0, 1, 2, 3}, {1, 3}}};
    const std::array<std::string, 4> names = {
      {"kinematics", "momentum", "volume", "fluid"}};
    for (unsigned int row = 0; row < ids.size(); ++row)
      {
        const auto active = columns[row];
        auto       term   = builder.term(ids[row], names[row]);
        term.residual([system, ids, row, active](const auto &context) {
          typename Builder::Model::Operation result;
          result.reinit_vector = [system, row](Block &dst, const bool omit) {
            dst.reinit(system->load.block(row), omit);
          };
          result.apply_add = [system, ids, row, active, &context](Block &dst) {
            for (const auto col : active)
              system->state->block(row, col).vmult_add(dst,
                                                       context.state(ids[col]));
            if (row != 2)
              system->rate->block(row, row).vmult_add(
                dst, context.derivative(ids[row]));
            dst -= system->load.block(row);
          };
          result.apply = [add = result.apply_add](Block &dst) {
            dst = 0.;
            add(dst);
          };
          return result;
        });
        for (const auto col : active)
          term.state(ids[col], Factory([system, row, col](const auto &) {
                       return matrix_operator<Block>(
                         std::shared_ptr<const Sparse>(
                           system->state, &system->state->block(row, col)));
                     }));
        if (row != 2)
          term.derivative(ids[row], Factory([system, row](const auto &) {
                            return matrix_operator<Block>(
                              std::shared_ptr<const Sparse>(
                                system->rate, &system->rate->block(row, row)));
                          }));
      }

    auto space =
      std::make_shared<FiniteElementSpaceView<dim, dim>>(problem.dof_handler(),
                                                         problem.mapping(),
                                                         constraints);
    const auto make = [&](const unsigned int row,
                          const unsigned int block,
                          const std::string &name,
                          const auto        &extractor) {
      const auto offset =
        block == 0 ? 0 : owned[0].size() + (block == 2 ? owned[1].size() : 0);
      return make_block_field(*space,
                              ids[row],
                              name,
                              extractor,
                              offset,
                              owned[block].size(),
                              owned[block],
                              relevant[block],
                              std::shared_ptr<const AffineConstraints<double>>(
                                system, &system->field_constraints[row]));
    };
    return {make(0, 0, "displacement", FEValuesExtractors::Vector(0)),
            make(1, 0, "velocity", FEValuesExtractors::Vector(0)),
            make(2, 1, "total_pressure", FEValuesExtractors::Scalar(dim)),
            make(3, 2, "pore_pressure", FEValuesExtractors::Scalar(dim + 1)),
            space};
  }

  /** Initialize this contributor's fields without touching other problems. */
  template <typename Adapter, typename Handle, int dim, typename Vector>
  void
  initialize_dynamic_biot_adapter_state(Adapter                       &adapter,
                                        const Handle                  &handle,
                                        const DynamicBiotProblem<dim> &problem,
                                        Vector                        &state,
                                        Vector                        &rate)
  {
    const auto &f                          = handle.fields();
    adapter.field(state, f.displacement)   = problem.solution().block(0);
    adapter.field(state, f.velocity)       = problem.solid_velocity();
    adapter.field(state, f.total_pressure) = problem.solution().block(1);
    adapter.field(state, f.pore_pressure)  = problem.solution().block(2);
    adapter.field(rate, f.displacement)    = problem.solid_velocity();
    adapter.field(rate, f.velocity)        = 0.;
    adapter.field(rate, f.total_pressure)  = 0.;
    adapter.field(rate, f.pore_pressure)   = 0.;
  }
} // namespace ImmersX
#endif
