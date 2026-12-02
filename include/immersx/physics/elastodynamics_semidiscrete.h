// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II
// library.
//
// ---------------------------------------------------------------------

#ifndef immersx_elastodynamics_semidiscrete_h
#define immersx_elastodynamics_semidiscrete_h

#include <deal.II/dofs/dof_tools.h>

#include <immersx/algebra/local_preconditioner.h>
#include <immersx/core/contributor.h>
#include <immersx/core/fe_space.h>
#include <immersx/core/semidiscrete_pde_models.h>
#include <immersx/physics/elastodynamics.h>

#include <memory>
#include <optional>
#include <utility>

namespace ImmersX
{
  template <int dim, int spacedim = dim>
  struct ElastodynamicsFields
  {
    using Space = FiniteElementSpaceView<dim, spacedim>;
    using VectorField =
      Field<dim, spacedim, dealii::FEValuesExtractors::Vector>;

    VectorField                  displacement;
    VectorField                  velocity;
    std::shared_ptr<const Space> space;
  };

  template <typename Builder, int dim, int spacedim = dim>
  ElastodynamicsFields<dim, spacedim>
  contribute(Builder                                   &builder,
             const ElastodynamicsSolver<dim, spacedim> &problem)
  {
    using VectorType = typename ElastodynamicsSolver<dim, spacedim>::VectorType;

    const auto free_components =
      [](const dealii::IndexSet                  &owned,
         const dealii::AffineConstraints<double> &constraints) {
        dealii::IndexSet result(owned.size());
        for (const auto index : owned)
          if (!constraints.is_constrained(index))
            result.add_index(index);
        result.compress();
        return result;
      };

    const auto displacement_id =
      builder.field("displacement",
                    problem.locally_owned_dofs(),
                    problem.locally_relevant_dofs(),
                    free_components(problem.locally_owned_dofs(),
                                    problem.constraints()));
    const auto velocity_id =
      builder.field("velocity",
                    problem.locally_owned_dofs(),
                    problem.locally_relevant_dofs(),
                    free_components(problem.locally_owned_dofs(),
                                    problem.velocity_constraints()));

    const auto mass =
      ImmersX::matrix_operator<VectorType>(problem.mass_matrix());
    // The kinematic rows D (u' - v) = 0 only enforce u' = v, so a diagonal D
    // suffices. The consistent mass would add its sparsity pattern a second
    // time to the Jacobian.
    const auto kinematic_mass =
      ImmersX::matrix_operator<VectorType>(problem.diagonal_mass_matrix());
    const auto stiffness =
      ImmersX::matrix_operator<VectorType>(problem.stiffness_matrix());
    const auto damping =
      ImmersX::matrix_operator<VectorType>(problem.damping_matrix());

    using MatrixOperator     = typename Builder::Model::MatrixOperator;
    using MatrixFactory      = typename Builder::Model::MatrixOperatorFactory;
    const auto freeze_matrix = [](const MatrixOperator &source) {
      const std::shared_ptr<const typename MatrixOperator::Matrix> owner =
        source.matrix();
      return ImmersX::matrix_operator<VectorType>(owner);
    };

    // Constraint membership is fixed within a spatial setup; time-dependent
    // inhomogeneities belong to the residual, not these matrix row masks.
    // Apply each mask before sharing its owner: constrained materializers
    // modify their destination and must not mutate an already shared matrix.
    struct SpatialMatrixVersions
    {
      std::optional<unsigned long> revision;
      MatrixOperator               mass;
      MatrixOperator               kinematic_mass;
      MatrixOperator               kinematic_velocity;
      MatrixOperator               kinematic_identity;
      MatrixOperator               damping;
    };
    const auto spatial_versions = std::make_shared<SpatialMatrixVersions>();
    const auto spatial_matrices = [&problem,
                                   spatial_versions,
                                   freeze_matrix,
                                   mass,
                                   kinematic_mass,
                                   damping]() -> const SpatialMatrixVersions & {
      const auto revision = problem.assembly_statistics().spatial_operators;
      if (!spatial_versions->revision ||
          *spatial_versions->revision != revision)
        {
          spatial_versions->mass =
            freeze_matrix(semidiscrete_detail::constrained_matrix_operator(
              mass, problem.velocity_constraints()));
          spatial_versions->kinematic_mass =
            freeze_matrix(semidiscrete_detail::constrained_matrix_operator(
              kinematic_mass, problem.constraints()));
          spatial_versions->kinematic_velocity =
            -1. * spatial_versions->kinematic_mass;
          spatial_versions->kinematic_identity = freeze_matrix(
            semidiscrete_detail::constrained_matrix_identity_operator(
              kinematic_mass, problem.constraints()));
          spatial_versions->damping = freeze_matrix(
            semidiscrete_detail::constrained_matrix_operator_with_identity(
              damping, problem.velocity_constraints()));
          spatial_versions->revision = revision;
        }
      return *spatial_versions;
    };
    const MatrixFactory mass_factory = [spatial_matrices](const auto &) {
      return spatial_matrices().mass;
    };
    const MatrixFactory kinematic_mass_factory =
      [spatial_matrices](const auto &) {
        return spatial_matrices().kinematic_mass;
      };
    const MatrixFactory kinematic_velocity_factory =
      [spatial_matrices](const auto &) {
        return spatial_matrices().kinematic_velocity;
      };
    const MatrixFactory kinematic_identity_factory =
      [spatial_matrices](const auto &) {
        return spatial_matrices().kinematic_identity;
      };
    const MatrixFactory damping_factory = [spatial_matrices](const auto &) {
      return spatial_matrices().damping;
    };

    struct StiffnessMatrixVersion
    {
      std::optional<std::pair<unsigned long, unsigned long>> revision;
      MatrixOperator                                         matrix;
    };
    const auto stiffness_version = std::make_shared<StiffnessMatrixVersion>();
    const MatrixFactory stiffness_factory = [&problem,
                                             stiffness_version,
                                             freeze_matrix,
                                             stiffness](const auto &context) {
      problem.update_boundary_operators(context.time());
      const auto &statistics = problem.assembly_statistics();
      const auto  revision   = std::make_pair(statistics.spatial_operators,
                                           statistics.robin_operators);
      if (!stiffness_version->revision ||
          *stiffness_version->revision != revision)
        {
          // Keep only the current version here. Snapshots own older versions
          // for exactly as long as they are needed by retained Jacobians.
          stiffness_version->matrix =
            freeze_matrix(semidiscrete_detail::constrained_matrix_operator(
              stiffness, problem.velocity_constraints()));
          stiffness_version->revision = revision;
        }
      return stiffness_version->matrix;
    };
    builder.preconditioner(displacement_id,
                           [](const auto &linearized_matrix,
                              const auto &prototype) {
                             return make_amg_preconditioner(linearized_matrix,
                                                            prototype);
                           });
    builder.preconditioner(
      velocity_id, [](const auto &linearized_matrix, const auto &prototype) {
        return make_amg_preconditioner(linearized_matrix, prototype);
      });

    builder.second_order_pair(
      displacement_id,
      velocity_id,
      [&problem]() {
        return problem.assembly_statistics().spatial_operators +
               problem.assembly_statistics().robin_operators;
      },
      [&problem]() {
        SecondOrderPreconditionerData data;
        data.constrained =
          dealii::IndexSet(problem.locally_owned_dofs().size());
        for (const auto &line : problem.constraints().get_lines())
          data.constrained.add_index(line.index);
        data.constrained.compress();
        if constexpr (dim == spacedim)
          data.amg_data.constant_modes_values =
            dealii::DoFTools::extract_rigid_body_modes(problem.mapping(),
                                                       problem.dof_handler());
        else
          for (unsigned int component = 0; component < spacedim; ++component)
            {
              const auto selected = dealii::DoFTools::extract_dofs(
                problem.dof_handler(),
                problem.fe().component_mask(
                  dealii::FEValuesExtractors::Scalar(component)));
              auto &mode = data.amg_data.constant_modes.emplace_back(
                problem.locally_owned_dofs().n_elements(), false);
              std::size_t local_index = 0;
              for (const auto index : problem.locally_owned_dofs())
                mode[local_index++] = selected.is_element(index);
            }
        data.amg_data.higher_order_elements =
          problem.dof_handler().get_fe().degree > 1;
        return data;
      });

    using Space = typename ElastodynamicsFields<dim, spacedim>::Space;
    auto space  = std::make_shared<Space>(finite_element_space_view(problem));
    const auto displacement =
      space->field(displacement_id,
                   "displacement",
                   dealii::FEValuesExtractors::Vector(0));
    const auto velocity = space->field(velocity_id,
                                       "velocity",
                                       dealii::FEValuesExtractors::Vector(0));

    // Coupling terms also need the boundary data at the candidate time.
    builder.context_update([&problem](const auto &context) {
      problem.update_constraints(context.time());
      problem.update_boundary_operators(context.time());
    });

    auto kinematic = builder.term(displacement_id, "kinematic");
    kinematic
      .residual([displacement_id, velocity_id, &problem, kinematic_mass](
                  const auto &context) {
        return semidiscrete_detail::constrained_residual(
          kinematic_mass.view * context.derivative(displacement_id) -
            kinematic_mass.view * context.state(velocity_id),
          context.state(displacement_id),
          problem.constraints());
      })
      .state(velocity_id, kinematic_velocity_factory)
      .state(displacement_id, kinematic_identity_factory)
      .derivative(displacement_id, kinematic_mass_factory);

    auto dynamics = builder.term(velocity_id, "dynamics");
    dynamics
      .residual(
        [velocity_id, displacement_id, &problem, mass, stiffness, damping](
          const auto &context) {
          const auto &v_dot  = context.derivative(velocity_id);
          auto        result = mass.view * v_dot +
                        stiffness.view * context.state(displacement_id) +
                        damping.view * context.state(velocity_id);
          typename SemiDiscreteModel<VectorType>::Operation forcing;
          forcing.reinit_vector = [&v_dot](VectorType &vector,
                                           const bool  omit) {
            vector.reinit(v_dot, omit);
          };
          forcing.apply = [&problem,
                           time = context.time()](VectorType &vector) {
            problem.body_force_at_time(time, vector);
          };
          forcing.apply_add = [&problem,
                               time = context.time()](VectorType &vector) {
            VectorType force;
            problem.body_force_at_time(time, force);
            vector += force;
          };
          return semidiscrete_detail::constrained_residual(
            result - forcing,
            context.state(velocity_id),
            problem.velocity_constraints());
        })
      .state(displacement_id, stiffness_factory)
      .state(velocity_id, damping_factory)
      .derivative(velocity_id, mass_factory);

    return {displacement, velocity, std::move(space)};
  }

  /** Initialize the two-field adapter state from the problem state. */
  template <typename Adapter,
            typename Fields,
            int dim,
            int spacedim,
            typename GlobalVector>
  void
  initialize_elastodynamics_adapter_state(
    Adapter                                   &adapter,
    const Fields                              &fields,
    const ElastodynamicsSolver<dim, spacedim> &problem,
    GlobalVector                              &state,
    GlobalVector                              &state_dot)
  {
    adapter.field(state, fields.fields().displacement) = problem.displacement();
    adapter.field(state, fields.fields().velocity)     = problem.velocity();
    adapter.field(state_dot, fields.fields().displacement) = problem.velocity();
    typename ElastodynamicsSolver<dim, spacedim>::VectorType acceleration;
    problem.initial_acceleration(acceleration);
    adapter.field(state_dot, fields.fields().velocity) = acceleration;
    // Mesh slaves are eliminated from the physical operators. Their rows
    // enforce only the inhomogeneous part of the closed boundary constraints.
    const auto initialize_mesh_slots =
      [](auto &values, auto &rates, const auto &constraints) {
        for (const auto &line : constraints.get_lines())
          if (!line.entries.empty() &&
              values.locally_owned_elements().is_element(line.index))
            {
              values[line.index] = line.inhomogeneity;
              rates[line.index]  = 0.;
            }
      };
    initialize_mesh_slots(adapter.field(state, fields.fields().displacement),
                          adapter.field(state_dot,
                                        fields.fields().displacement),
                          problem.constraints());
    initialize_mesh_slots(adapter.field(state, fields.fields().velocity),
                          adapter.field(state_dot, fields.fields().velocity),
                          problem.velocity_constraints());
  }
} // namespace ImmersX

#endif // immersx_elastodynamics_semidiscrete_h
