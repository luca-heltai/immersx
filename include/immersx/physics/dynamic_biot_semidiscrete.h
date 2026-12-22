// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_dynamic_biot_semidiscrete_h
#define immersx_dynamic_biot_semidiscrete_h

#include <immersx/algebra/local_preconditioner.h>
#include <immersx/core/block_field.h>
#include <immersx/core/contributor.h>
#include <immersx/physics/dynamic_biot.h>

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
       field("velocity", 1, 1),
       builder.algebraic_field("total_pressure", owned[2], relevant[2]),
       field("pore_pressure", 3, 3)}};


    builder.group_preconditioner(
      {{ids.begin(), ids.end()},
       [&problem,
        system,
        previous = std::shared_ptr<typename Problem::MatrixType>(),
        last     = -1.,
        inverse =
          typename BiotPreconditioner<dim>::Action()](double weight) mutable {
         if (!inverse || previous != system->state || last != weight)
           {
             inverse = BiotPreconditioner<dim>::build(problem, *system, weight);
             previous = system->state;
             last     = weight;
           }
         return inverse;
       }});
    // Each row lists the nonzero columns of dF/dy. Only the kinematic,
    // momentum and fluid equations also have a diagonal dF/dydot block.
    const std::array<std::vector<unsigned int>, 4> columns = {
      {{1}, {0, 1, 2, 3}, {0, 1, 2, 3}, {1, 3}}};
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
                          const std::string &name,
                          const auto        &extractor) {
      const auto              block  = row;
      types::global_dof_index offset = 0;
      for (unsigned int j = 0; j < row; ++j)
        offset += owned[j].size();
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
    return {make(0, "displacement", FEValuesExtractors::Vector(0)),
            make(1, "velocity", FEValuesExtractors::Vector(dim)),
            make(2, "total_pressure", FEValuesExtractors::Scalar(2 * dim)),
            make(3, "pore_pressure", FEValuesExtractors::Scalar(2 * dim + 1)),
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
    const auto &f = handle.fields();

    const auto copy = [&](const auto &field, unsigned int i) {
      adapter.field(state, field) = problem.solution().block(i);
      adapter.field(rate, field)  = problem.initial_rate().block(i);
    };
    copy(f.displacement, 0);
    copy(f.velocity, 1);
    copy(f.total_pressure, 2);
    copy(f.pore_pressure, 3);
  }
} // namespace ImmersX
#endif
