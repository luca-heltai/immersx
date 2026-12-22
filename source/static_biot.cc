// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/linear_operator.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <immersx/core/integration_support.h>
#include <immersx/core/robin_boundary.h>
#include <immersx/physics/static_biot.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace ImmersX
{
  namespace
  {
    // Only the displacement block carries a physical velocity.
    template <int dim>
    class SolidVelocity : public DataPostprocessorVector<dim>
    {
    public:
      SolidVelocity()
        : DataPostprocessorVector<dim>("velocity", update_values)
      {}

      void
      evaluate_vector_field(const DataPostprocessorInputs::Vector<dim> &inputs,
                            std::vector<Vector<double>> &output) const override
      {
        for (unsigned int q = 0; q < output.size(); ++q)
          for (unsigned int d = 0; d < dim; ++d)
            output[q][d] = inputs.solution_values[q][d];
      }
    };

    template <int dim>
    class FunctionAtTime : public Function<dim>
    {
    public:
      FunctionAtTime(ModulatedParsedFunction<dim> &function, const double time)
        : Function<dim>(
            static_cast<const Function<dim> &>(function).n_components,
            time)
        , function(function)
        , scale(function.scale(time))
      {
        function.set_time(time);
      }

      double
      value(const Point<dim> &point, const unsigned int c = 0) const override
      {
        return scale * function.value(point, c);
      }

      Tensor<1, dim>
      gradient(const Point<dim> &point, const unsigned int c = 0) const override
      {
        return scale * function.gradient(point, c);
      }

    private:
      const ModulatedParsedFunction<dim> &function;
      const double                        scale;
    };

    template <int dim>
    ModulatedParsedFunction<dim> &
    select_function(
      const typename StaticBiotParameters<dim>::FunctionsById &overrides,
      const unsigned int                                       id,
      ModulatedParsedFunction<dim>                            &fallback)
    {
      const auto found = overrides.find(id);
      return found == overrides.end() ? fallback : *found->second;
    }
  } // namespace

  template <int dim>
  BiotMaterial<dim>::BiotMaterial(const std::string &section,
                                  const bool         dynamic)
    : ParameterAcceptor(section)
  {
    fiber_direction[0] = hydraulic_direction[0] = 1.;
    const Patterns::Double nonnegative(0.);
    if (dynamic)
      {
        add_parameter("Density",
                      density,
                      "Solid inertia per unit volume.",
                      prm,
                      nonnegative);
        add_parameter("Shear viscosity", shear_viscosity, "", prm, nonnegative);
        add_parameter("Fiber viscosity", fiber_viscosity, "", prm, nonnegative);
        add_parameter("Bulk viscosity",
                      bulk_viscosity,
                      "Viscosity multiplying the volumetric strain rate.",
                      prm,
                      nonnegative);
      }
    add_parameter("Shear modulus",
                  shear_modulus,
                  "Drained shear modulus.",
                  prm,
                  nonnegative);
    add_parameter("Bulk compliance",
                  bulk_compliance,
                  "Reciprocal drained bulk modulus.",
                  prm,
                  nonnegative);
    add_parameter("Fiber modulus", fiber_modulus, "", prm, nonnegative);
    add_parameter("Fiber direction", fiber_direction);
    add_parameter("Biot coefficient", biot_coefficient);
    add_parameter("Biot anisotropy",
                  biot_anisotropy,
                  "Deviatoric coefficient along the fiber direction.");
    add_parameter("Storage coefficient", storage, "", prm, nonnegative);
    add_parameter(
      "Transverse mobility", transverse_mobility, "", prm, nonnegative);
    add_parameter("Axial mobility", axial_mobility, "", prm, nonnegative);
    add_parameter("Hydraulic direction", hydraulic_direction);
    parse_parameters_call_back.connect([this]() {
      AssertThrow(
        shear_modulus > 0. && transverse_mobility > 0. && axial_mobility > 0.,
        ExcMessage("Shear modulus and Darcy mobilities must be positive."));
      unit_axis(fiber_direction);
      unit_axis(hydraulic_direction);
    });
  }

  template <int dim>
  Tensor<1, dim>
  BiotMaterial<dim>::unit_axis(const Tensor<1, dim> &direction) const
  {
    const double length = direction.norm();
    AssertThrow(length > 0.,
                ExcMessage("Material directions must be nonzero."));
    return direction / length;
  }

  template <int dim>
  SymmetricTensor<2, dim>
  BiotMaterial<dim>::fiber() const
  {
    const auto axis = unit_axis(fiber_direction);
    return deviator(symmetrize(outer_product(axis, axis)));
  }

  template <int dim>
  SymmetricTensor<2, dim>
  BiotMaterial<dim>::deviatoric_biot() const
  {
    return biot_anisotropy * fiber();
  }

  template <int dim>
  SymmetricTensor<2, dim>
  BiotMaterial<dim>::mobility() const
  {
    const auto axis = unit_axis(hydraulic_direction);
    return transverse_mobility * unit_symmetric_tensor<dim>() +
           (axial_mobility - transverse_mobility) *
             symmetrize(outer_product(axis, axis));
  }

  template <int dim, bool dynamic>
  BiotParameters<dim, dynamic>::BiotParameters(const std::string &section)
    : ParameterAcceptor(section)
    , section_path([this]() {
      std::string path = "/";
      for (const auto &name : get_section_path())
        path += name + "/";
      return path;
    }())
    , domain_parameters(section_path + "Domain")
    , default_material(section_path + "Material properties/default", dynamic)
    , body_force(section_path + "Functions/Right hand side", dim)
    , source(section_path + "Functions/Fluid source", 1)
    , dirichlet(section_path + "Functions/Dirichlet boundary conditions",
                dim + 2)
    , traction(section_path + "Functions/Neumann boundary conditions", dim)
    , outward_flux(section_path + "Functions/Outward Darcy flux", 1)
    , robin_coefficient(section_path + "Functions/Robin coefficient", 1)
    , robin_rhs(section_path + "Functions/Robin boundary conditions", dim)
    , initial(section_path + "Functions/Initial solution", dim + 2)
    , exact(section_path + "Functions/Exact solution", dim + 2)
    , solver_control(section_path + "Solver/Control")
  {
    if constexpr (dynamic)
      {
        initial_velocity = std::make_unique<ParsedFunction>(
          section_path + "Functions/Initial velocity", dim);
        velocity_boundary = std::make_unique<ParsedFunction>(
          section_path + "Functions/Velocity boundary", dim);
      }
    domain_parameters.initial_refinement = 2;
    domain_parameters.arguments_for_grid = "0: 1: false";
    solver_control.declare_parameters_call_back.connect([this]() {
      prm.declare_entry("Max steps", "300", Patterns::Integer(1));
      prm.declare_entry("Tolerance", "1e-14", Patterns::Double(0.));
      prm.declare_entry("Reduction", "1e-10", Patterns::Double(0., 1.));
    });
    add_parameter("FE degree",
                  fe_degree,
                  "Displacement degree; pressures use one degree less.",
                  prm,
                  Patterns::Integer(2));
    add_parameter("Quadrature order",
                  quadrature_order,
                  "Zero selects FE degree plus two.");
    add_parameter("Dirichlet boundary ids", displacement_ids);
    add_parameter("Pore pressure boundary ids", pressure_ids);
    add_parameter("Neumann boundary ids", traction_ids);
    add_parameter("Flux boundary ids", flux_ids);
    add_parameter("Robin boundary ids", robin_ids);
    add_parameter("Rhs material ids", rhs_material_ids);
    add_parameter("Fix total pressure",
                  fix_total_pressure,
                  "Pin one total pressure DoF for a constant nullspace.");
    add_parameter("Fix pore pressure",
                  fix_pore_pressure,
                  "Pin one pore pressure DoF for a constant nullspace.");
    add_parameter("Output directory", output_directory);
    add_parameter("Output name", output_name);
    add_parameter("Write VTU", write_vtu);
    add_parameter("Output every n steps",
                  output_every_n_steps,
                  "Write a PVD series including the initial and final states. "
                  "Zero writes only the final VTU of each refinement cycle.");

    enter_subsection("Material properties");
    add_parameter("Material tags by material id", material_tags);
    leave_subsection();
    enter_subsection("Time");
    add_parameter("Initial time", initial_time);
    add_parameter("Final time", final_time);
    add_parameter("Number of steps", time_steps, "", prm, Patterns::Integer(1));
    leave_subsection();
    enter_subsection("Refinement");
    add_parameter("Number of refinement cycles",
                  refinement_cycles,
                  "",
                  prm,
                  Patterns::Integer(1));
    add_parameter(
      "Refine", refinement, "", prm, Patterns::Selection("space|time"));
    leave_subsection();
    enter_subsection("Error");
    add_parameter("Compute errors", compute_errors);
    add_parameter(
      "Minimum L2 rates",
      minimum_rates,
      "Displacement, total pressure, pore pressure. Zero disables a check.",
      prm,
      Patterns::List(Patterns::Double(0.), 3, 3));
    add_parameter(
      "Maximum L2 errors",
      maximum_errors,
      "Displacement, total pressure, pore pressure. Zero disables a check.",
      prm,
      Patterns::List(Patterns::Double(0.), 3, 3));
    leave_subsection();

    enter_subsection("Solver");
    add_parameter("Inner maximum iterations",
                  inner_max_iterations,
                  "",
                  prm,
                  Patterns::Integer(1));
    add_parameter("Inner relative tolerance",
                  inner_relative_tolerance,
                  "",
                  prm,
                  Patterns::Double(1e-12, 0.99));
    add_parameter(
      "Krylov basis size", krylov_basis_size, "", prm, Patterns::Integer(2));
    leave_subsection();

    parse_parameters_call_back.connect([this]() {
      // Declare overrides before the first parameter pass visits them.
      // Newly registered acceptors are parsed in that same pass.
      this->leave_my_subsection(this->prm);
      const auto register_functions = [this](const auto        &ids,
                                             auto              &functions,
                                             const auto        &fallback,
                                             const std::string &name) {
        for (const auto id : ids)
          if (functions.count(id) == 0)
            {
              auto function = std::make_unique<ParsedFunction>(
                section_path + "Functions/" + name + " " + std::to_string(id),
                static_cast<const Function<dim> &>(fallback).n_components);
              function->set_fallback_configuration_source(&fallback);
              function->enter_my_subsection(this->prm);
              function->declare_parameters(this->prm);
              function->leave_my_subsection(this->prm);
              functions.emplace(id, std::move(function));
            }
      };
      auto dirichlet_ids = displacement_ids;
      dirichlet_ids.insert(pressure_ids.begin(), pressure_ids.end());
      register_functions(rhs_material_ids,
                         body_force_by_id,
                         body_force,
                         "Right hand side");
      register_functions(rhs_material_ids,
                         source_by_id,
                         source,
                         "Fluid source");
      register_functions(dirichlet_ids,
                         dirichlet_by_id,
                         dirichlet,
                         "Dirichlet boundary conditions");
      if constexpr (dynamic)
        register_functions(displacement_ids,
                           velocity_boundary_by_id,
                           *velocity_boundary,
                           "Velocity boundary");
      register_functions(traction_ids,
                         traction_by_id,
                         traction,
                         "Neumann boundary conditions");
      register_functions(flux_ids,
                         flux_by_id,
                         outward_flux,
                         "Outward Darcy flux");
      register_functions(robin_ids,
                         robin_coefficient_by_id,
                         robin_coefficient,
                         "Robin coefficient");
      register_functions(robin_ids,
                         robin_rhs_by_id,
                         robin_rhs,
                         "Robin boundary conditions");

      for (const auto &entry : material_tags)
        if (const auto &tag = entry.second;
            materials.count(tag) == 0 && tag != "default")
          {
            AssertThrow(!tag.empty() && tag.find('/') == std::string::npos,
                        ExcMessage("Material tags must name one subsection."));
            materials.emplace(tag,
                              std::make_unique<BiotMaterial<dim>>(
                                section_path + "Material properties/" + tag,
                                dynamic));
          }
      this->enter_my_subsection(this->prm);
    });
  }

  template <int dim, bool dynamic>
  const BiotMaterial<dim> &
  BiotParameters<dim, dynamic>::material(const types::material_id id) const
  {
    const auto tag = material_tags.find(id);
    return tag == material_tags.end() || tag->second == "default" ?
             default_material :
             *materials.at(tag->second);
  }

  template <int dim, bool dynamic>
  BiotProblem<dim, dynamic>::BiotProblem(
    const BiotParameters<dim, dynamic> &parameters,
    const MPI_Comm                      communicator)
    : parameters(parameters)
    , communicator(communicator)
    , domain(std::make_unique<Domain<dim>>(parameters.domain_parameters,
                                           communicator))
    , pcout(std::cout, Utilities::MPI::this_mpi_process(communicator) == 0)
    , timer(communicator, pcout, TimerOutput::never, TimerOutput::wall_times)
  {}

  template <int dim, bool dynamic>
  const DoFHandler<dim> &
  BiotProblem<dim, dynamic>::dof_handler() const
  {
    return dofs;
  }

  template <int dim, bool dynamic>
  const Mapping<dim> &
  BiotProblem<dim, dynamic>::mapping() const
  {
    return compatibility::linear_mapping<dim, dim>(fe->reference_cell());
  }

  template <int dim, bool dynamic>
  const typename BiotProblem<dim, dynamic>::VectorType &
  BiotProblem<dim, dynamic>::solution() const
  {
    return state;
  }

  template <int dim, bool dynamic>
  double
  BiotProblem<dim, dynamic>::time() const
  {
    return current_time;
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::setup(const bool standalone)
  {
    const auto reference =
      detail::uniform_reference_cell(domain->triangulation());
    AssertThrow(reference.has_value(),
                ExcMessage("The Biot mesh has no cells."));
    const auto degree = parameters.fe_degree;
    if (reference->is_hyper_cube())
      fe = std::make_unique<FESystem<dim>>(FE_Q<dim>(degree),
                                           dim,
                                           FE_Q<dim>(degree - 1),
                                           2);
    else if (reference->is_simplex())
      fe = std::make_unique<FESystem<dim>>(FE_SimplexP<dim>(degree),
                                           dim,
                                           FE_SimplexP<dim>(degree - 1),
                                           2);
    AssertThrow(fe != nullptr,
                ExcMessage("Biot requires hypercube or simplex cells."));
    const auto order = parameters.quadrature_order == 0 ?
                         degree + 2 :
                         parameters.quadrature_order;
    quadrature       = std::make_unique<Quadrature<dim>>(
      compatibility::gauss_quadrature<dim>(*reference, order));
    face_quadrature = std::make_unique<Quadrature<dim - 1>>(
      compatibility::gauss_quadrature<dim - 1>(
        reference->face_reference_cell(0), order));

    dofs.distribute_dofs(*fe);
    std::vector<unsigned int> components(dim + 2, 0);
    components[dim]     = 1;
    components[dim + 1] = 2;
    DoFRenumbering::component_wise(dofs, components);
    block_sizes = DoFTools::count_dofs_per_fe_block(dofs, components);
    owned       = dofs.locally_owned_dofs();
    relevant    = DoFTools::extract_locally_relevant_dofs(dofs);
    owned_blocks.clear();
    relevant_blocks.clear();
    types::global_dof_index offset = 0;
    for (const auto size : block_sizes)
      {
        owned_blocks.push_back(owned.get_view(offset, offset + size));
        relevant_blocks.push_back(relevant.get_view(offset, offset + size));
        offset += size;
      }

    current_time = parameters.initial_time;
    update_constraints();
    state.reinit(owned_blocks, communicator);
    rhs.reinit(owned_blocks, communicator);
    ghosted_state.reinit(owned_blocks, relevant_blocks, communicator);
    if constexpr (dynamic)
      {
        velocity.reinit(owned_blocks, communicator);
        ghosted_velocity.reinit(owned_blocks, relevant_blocks, communicator);
      }
    if (!standalone)
      return;

    BlockDynamicSparsityPattern pattern(relevant_blocks);
    DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
    SparsityTools::distribute_sparsity_pattern(pattern,
                                               owned,
                                               communicator,
                                               relevant);
    elastic_amg.reset();
    pressure_amg.reset();
    total_mass.reset();
    matrix_step = 0.;
    matrix.reinit(owned_blocks, pattern, communicator);

    Table<2, DoFTools::Coupling> coupling(dim + 2, dim + 2);
    for (unsigned int i = 0; i < dim + 2; ++i)
      for (unsigned int j = 0; j < dim + 2; ++j)
        coupling[i][j] =
          components[i] == components[j] ? DoFTools::always : DoFTools::none;
    BlockDynamicSparsityPattern diagonal_pattern(relevant_blocks);
    DoFTools::make_sparsity_pattern(
      dofs, coupling, diagonal_pattern, constraints, false);
    SparsityTools::distribute_sparsity_pattern(diagonal_pattern,
                                               owned,
                                               communicator,
                                               relevant);
    preconditioner_matrix.reinit(owned_blocks, diagonal_pattern, communicator);
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::update_constraints()
  {
    make_constraints(current_time, constraints);
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::make_constraints(
    const double               time,
    AffineConstraints<double> &result) const
  {
    result.clear();
    result.reinit(owned, relevant);
    DoFTools::make_hanging_node_constraints(dofs, result);
    for (const auto &field : {std::pair{&parameters.displacement_ids,
                                        fe->component_mask(displacement)},
                              std::pair{&parameters.pressure_ids,
                                        fe->component_mask(pore_pressure)}})
      for (const auto id : *field.first)
        {
          FunctionAtTime<dim> function(
            select_function<dim>(parameters.dirichlet_by_id,
                                 id,
                                 parameters.dirichlet),
            time);
          VectorTools::interpolate_boundary_values(
            mapping(), dofs, id, function, result, field.second);
        }
    if (parameters.fix_total_pressure && relevant.is_element(block_sizes[0]))
      result.constrain_dof_to_zero(block_sizes[0]);
    const auto pore_offset = block_sizes[0] + block_sizes[1];
    if (parameters.fix_pore_pressure && relevant.is_element(pore_offset))
      result.constrain_dof_to_zero(pore_offset);
    result.close();
  }
  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::assemble_step(const double step)
  {
    TimerOutput::Scope scope(timer, "Assemble");
    update_constraints();
    const bool rebuild = matrix_step != step || !parameters.robin_ids.empty();
    if (rebuild)
      {
        elastic_amg.reset();
        pressure_amg.reset();
        total_mass.reset();
        matrix                = 0.;
        preconditioner_matrix = 0.;
      }
    rhs = 0.;

    FEValues<dim>      values(mapping(),
                         *fe,
                         *quadrature,
                         update_values | update_gradients |
                           update_quadrature_points | update_JxW_values);
    FEFaceValues<dim>  face_values(mapping(),
                                  *fe,
                                  *face_quadrature,
                                  update_values | update_quadrature_points |
                                    update_JxW_values);
    const auto         n = fe->n_dofs_per_cell();
    FullMatrix<double> local_matrix(n, n), local_preconditioner(n, n);
    Vector<double>     local_rhs(n);
    std::vector<types::global_dof_index> indices(n);
    std::vector<double>                  old_total(quadrature->size()),
      old_pore(quadrature->size());
    std::vector<SymmetricTensor<2, dim>> old_strain(quadrature->size());

    std::vector<Tensor<1, dim>> old_u, old_v;
    if constexpr (dynamic)
      {
        old_u.resize(quadrature->size());
        old_v.resize(quadrature->size());
      }

    struct Shape
    {
      SymmetricTensor<2, dim> strain;
      Tensor<1, dim>          value, pore_gradient;
      double divergence, fiber_strain, deviatoric_content, total, pore;
    };
    std::vector<Shape> shape(n);

    unsigned int invalid_robin = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          local_matrix         = 0.;
          local_preconditioner = 0.;
          local_rhs            = 0.;
          values.reinit(cell);
          if constexpr (dynamic)
            {
              values[displacement].get_function_values(ghosted_state, old_u);
              values[displacement].get_function_values(ghosted_velocity, old_v);
            }
          else
            values[total_pressure].get_function_values(ghosted_state,
                                                       old_total);
          values[pore_pressure].get_function_values(ghosted_state, old_pore);
          values[displacement].get_function_symmetric_gradients(ghosted_state,
                                                                old_strain);

          cell->get_dof_indices(indices);
          const bool needs_lifting = std::any_of(
            indices.begin(), indices.end(), [this](const auto index) {
              return constraints.is_inhomogeneously_constrained(index);
            });

          const auto   id       = cell->material_id();
          const auto  &material = parameters.material(id);
          const auto   fiber    = material.fiber();
          const auto   biot     = material.deviatoric_biot();
          const auto   mobility = material.mobility();
          const double alpha    = material.biot_coefficient;
          // Condense v = (u - u_old)/dt and normalize the volume row
          // so its displacement coupling is still -div u.
          const double tau =
            dynamic ? material.bulk_compliance * material.bulk_viscosity : 0.;
          const double chi  = material.bulk_compliance / (1. + tau / step);
          const double mass = dynamic ? material.density / (step * step) : 0.;
          const double shear_rate =
            dynamic ? 2. * material.shear_viscosity / step : 0.;
          const double fiber_rate =
            dynamic ? material.fiber_viscosity / step : 0.;
          const double two_mu       = 2. * material.shear_modulus + shear_rate;
          const double accumulation = material.storage + alpha * alpha * chi;
          const double total_weight = chi + 1. / two_mu;
          const double pore_weight  = accumulation + (biot * biot) / two_mu;

          const FunctionAtTime<dim> load(
            select_function<dim>(parameters.body_force_by_id,
                                 id,
                                 parameters.body_force),
            current_time);
          const FunctionAtTime<dim> source(
            select_function<dim>(parameters.source_by_id,
                                 id,
                                 parameters.source),
            current_time);

          for (const auto q : values.quadrature_point_indices())
            {
              const auto    &point = values.quadrature_point(q);
              Tensor<1, dim> force;
              for (unsigned int d = 0; d < dim; ++d)
                force[d] = load.value(point, d);

              double old_content =
                material.storage * old_pore[q] + biot * old_strain[q];
              double                  volume_rhs = 0.;
              SymmetricTensor<2, dim> viscous_history;
              if constexpr (dynamic)
                {
                  force += mass * (old_u[q] + step * old_v[q]);
                  viscous_history =
                    shear_rate * deviator(old_strain[q]) +
                    fiber_rate * (fiber * old_strain[q]) * fiber;
                  volume_rhs = -tau / (step + tau) * trace(old_strain[q]);
                  old_content += alpha * trace(old_strain[q]);
                }
              else
                old_content +=
                  alpha * chi * (alpha * old_pore[q] - old_total[q]);
              const double content_rhs =
                old_content + step * source.value(point);

              for (unsigned int i = 0; i < n; ++i)
                {
                  const auto strain =
                    values[displacement].symmetric_gradient(i, q);
                  shape[i] = {deviator(strain),
                              values[displacement].value(i, q),
                              values[pore_pressure].gradient(i, q),
                              trace(strain),
                              fiber * strain,
                              biot * strain,
                              values[total_pressure].value(i, q),
                              values[pore_pressure].value(i, q)};
                }
              for (unsigned int i = 0; i < n; ++i)
                {
                  const auto &test = shape[i];
                  local_rhs(i) +=
                    (force * test.value + viscous_history * test.strain +
                     volume_rhs * test.total - content_rhs * test.pore) *
                    values.JxW(q);
                  if (rebuild || needs_lifting)
                    for (unsigned int j = 0; j < n; ++j)
                      {
                        const auto  &trial = shape[j];
                        const double stiffness =
                          mass * (trial.value * test.value) +
                          two_mu * (trial.strain * test.strain) +
                          (material.fiber_modulus + fiber_rate) *
                            trial.fiber_strain * test.fiber_strain;
                        const double darcy =
                          step * ((mobility * trial.pore_gradient) *
                                  test.pore_gradient);
                        // Bulk viscosity makes the constraint rate-dependent.
                        // Keep the original fluid content in the dynamic mass
                        // row.
                        const double volume_content =
                          dynamic ? trial.divergence :
                                    chi * (alpha * trial.pore - trial.total);
                        local_matrix(i, j) +=
                          (stiffness - trial.total * test.divergence -
                           test.total * trial.divergence -
                           trial.pore * test.deviatoric_content -
                           test.pore * (trial.deviatoric_content +
                                        alpha * volume_content) -
                           chi * (trial.total - alpha * trial.pore) *
                             test.total -
                           material.storage * trial.pore * test.pore - darcy) *
                          values.JxW(q);
                        if (rebuild)
                          local_preconditioner(i, j) +=
                            (stiffness +
                             two_mu * trial.divergence * test.divergence +
                             total_weight * trial.total * test.total +
                             pore_weight * trial.pore * test.pore + darcy) *
                            values.JxW(q);
                      }
                }
            }

          invalid_robin |= assemble_boundary(cell,
                                             face_values,
                                             current_time,
                                             step,
                                             local_matrix,
                                             local_rhs,
                                             &local_preconditioner);

          if (rebuild)
            {
              constraints.distribute_local_to_global(
                local_matrix, local_rhs, indices, matrix, rhs);
              constraints.distribute_local_to_global(local_preconditioner,
                                                     indices,
                                                     preconditioner_matrix);
            }
          else
            {
              // Scatter with the homogeneous constraints after removing the
              // action of the current inhomogeneous boundary lifting.
              if (needs_lifting)
                for (unsigned int j = 0; j < n; ++j)
                  if (const double offset =
                        constraints.get_inhomogeneity(indices[j]);
                      offset != 0.)
                    for (unsigned int i = 0; i < n; ++i)
                      local_rhs(i) -= local_matrix(i, j) * offset;
              constraints.distribute_local_to_global(local_rhs, indices, rhs);
            }
        }

    robin_detail::assert_valid_boundary_data(invalid_robin, communicator);
    if (rebuild)
      {
        matrix.compress(VectorOperation::add);
        preconditioner_matrix.compress(VectorOperation::add);
        matrix_step = step;
      }
    rhs.compress(VectorOperation::add);
  }

  template <int dim, bool dynamic>
  unsigned int
  BiotProblem<dim, dynamic>::assemble_boundary(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    FEFaceValues<dim>                                    &face_values,
    const double                                          time,
    const double                                          flux_factor,
    FullMatrix<double>                                   &local_matrix,
    Vector<double>                                       &local_rhs,
    FullMatrix<double> *local_preconditioner) const
  {
    unsigned int invalid_robin = 0;
    const auto   n             = fe->n_dofs_per_cell();
    for (const auto face : cell->face_indices())
      if (cell->face(face)->at_boundary())
        {
          const auto boundary = cell->face(face)->boundary_id();
          const bool apply_traction =
            parameters.traction_ids.count(boundary) != 0;
          const bool apply_flux  = parameters.flux_ids.count(boundary) != 0;
          const bool apply_robin = parameters.robin_ids.count(boundary) != 0;
          if (!apply_traction && !apply_flux && !apply_robin)
            continue;
          face_values.reinit(cell, face);

          if (apply_robin)
            {
              const FunctionAtTime<dim> coefficient(
                select_function<dim>(parameters.robin_coefficient_by_id,
                                     boundary,
                                     parameters.robin_coefficient),
                time);
              const FunctionAtTime<dim> data(
                select_function<dim>(parameters.robin_rhs_by_id,
                                     boundary,
                                     parameters.robin_rhs),
                time);
              Vector<double> unused_rhs(n);
              invalid_robin |= robin_detail::add_face_terms(face_values,
                                                            displacement,
                                                            coefficient,
                                                            data,
                                                            local_matrix,
                                                            local_rhs);
              if (local_preconditioner)
                invalid_robin |=
                  robin_detail::add_face_terms(face_values,
                                               displacement,
                                               coefficient,
                                               data,
                                               *local_preconditioner,
                                               unused_rhs);
            }
          const FunctionAtTime<dim> traction(
            select_function<dim>(parameters.traction_by_id,
                                 boundary,
                                 parameters.traction),
            time);
          const FunctionAtTime<dim> flux(
            select_function<dim>(parameters.flux_by_id,
                                 boundary,
                                 parameters.outward_flux),
            time);
          for (const auto q : face_values.quadrature_point_indices())
            {
              const auto    &point = face_values.quadrature_point(q);
              Tensor<1, dim> stress;
              if (apply_traction)
                for (unsigned int d = 0; d < dim; ++d)
                  stress[d] = traction.value(point, d);
              const double outward = apply_flux ? flux.value(point) : 0.;
              for (unsigned int i = 0; i < n; ++i)
                local_rhs(i) +=
                  (stress * face_values[displacement].value(i, q) +
                   flux_factor * outward *
                     face_values[pore_pressure].value(i, q)) *
                  face_values.JxW(q);
            }
        }
    return invalid_robin;
  }

  template <int dim, bool dynamic>
  unsigned int
  BiotProblem<dim, dynamic>::solve_step()
  {
    if (!elastic_amg)
      {
        elastic_amg  = std::make_unique<ImmersXLA::MPI::PreconditionAMG>();
        pressure_amg = std::make_unique<ImmersXLA::MPI::PreconditionAMG>();
        total_mass   = std::make_unique<ImmersXLA::MPI::PreconditionJacobi>();
        TimerOutput::Scope scope(timer, "Build preconditioner");
        typename ImmersXLA::MPI::PreconditionAMG::AdditionalData elastic_data;
        typename ImmersXLA::MPI::PreconditionAMG::AdditionalData pressure_data;
#ifdef IMMERSX_USE_PETSC_LA
        elastic_data.symmetric_operator  = true;
        pressure_data.symmetric_operator = true;
#else
        // The AMG block only has displacement rows. Use its local order
        // when supplying component-wise translational modes.
        elastic_data.constant_modes.assign(
          dim, std::vector<bool>(owned_blocks[0].n_elements(), false));
        for (unsigned int component = 0; component < dim; ++component)
          {
            const auto component_dofs = DoFTools::extract_dofs(
              dofs, fe->component_mask(FEValuesExtractors::Scalar(component)));
            unsigned int local = 0;
            for (const auto index : owned_blocks[0])
              elastic_data.constant_modes[component][local++] =
                component_dofs.is_element(index);
          }
        elastic_data.higher_order_elements = true;
#endif
        elastic_amg->initialize(preconditioner_matrix.block(0, 0),
                                elastic_data);
        total_mass->initialize(preconditioner_matrix.block(1, 1));
        pressure_amg->initialize(preconditioner_matrix.block(2, 2),
                                 pressure_data);
      }
    TimerOutput::Scope scope(timer, "Krylov solve");
    using Block = ImmersXLA::MPI::Vector;
    Block total_rhs, pore_rhs;
    total_rhs.reinit(state.block(1));
    pore_rhs.reinit(state.block(2));
    ReductionControl           inner_control(parameters.inner_max_iterations,
                                   0.,
                                   parameters.inner_relative_tolerance);
    SolverCG<Block>            inner_solver(inner_control);
    LinearOperator<VectorType> precondition;
    precondition.vmult = [&](VectorType &dst, const VectorType &src) {
      dst.block(0) = 0.;
      inner_solver.solve(preconditioner_matrix.block(0, 0),
                         dst.block(0),
                         src.block(0),
                         *elastic_amg);

      // The Schur complement has negative sign in both pressure rows.
      matrix.block(1, 0).vmult(total_rhs, dst.block(0));
      total_rhs.sadd(1., -1., src.block(1));
      total_mass->vmult(dst.block(1), total_rhs);

      matrix.block(2, 0).vmult(pore_rhs, dst.block(0));
      matrix.block(2, 1).vmult_add(pore_rhs, dst.block(1));
      pore_rhs.sadd(1., -1., src.block(2));
      dst.block(2) = 0.;
      inner_solver.solve(preconditioner_matrix.block(2, 2),
                         dst.block(2),
                         pore_rhs,
                         *pressure_amg);
    };

    constraints.set_zero(state);
    VectorType residual;
    residual.reinit(rhs);
    const double initial_residual = matrix.residual(residual, state, rhs);
    SolverFGMRES<VectorType> solver(
      parameters.solver_control,
      typename SolverFGMRES<VectorType>::AdditionalData(
        parameters.krylov_basis_size));
    solver.solve(matrix, state, rhs, precondition);
    const double norm = matrix.residual(residual, state, rhs);
    const double target =
      std::max(parameters.solver_control.tolerance(),
               parameters.solver_control.reduction() * initial_residual);
    AssertThrow(norm <= 5. * target,
                SolverControl::NoConvergence(
                  parameters.solver_control.last_step(), norm));
    constraints.distribute(state);
    ghosted_state = state;
    return parameters.solver_control.last_step();
  }

  template <int dim, bool dynamic>
  std::array<double, 5>
  BiotProblem<dim, dynamic>::compute_errors() const
  {
    const FunctionAtTime<dim> exact(parameters.exact, current_time);
    const auto                measure = [&](const unsigned int          first_component,
                             const unsigned int          n_components,
                             const VectorTools::NormType norm) {
      const ComponentSelectFunction<dim> weight(
        std::make_pair(first_component, first_component + n_components),
        dim + 2);
      Vector<float> cell_errors(domain->triangulation().n_active_cells());
      VectorTools::integrate_difference(mapping(),
                                        dofs,
                                        ghosted_state,
                                        exact,
                                        cell_errors,
                                        *quadrature,
                                        norm,
                                        &weight);
      return VectorTools::compute_global_error(domain->triangulation(),
                                               cell_errors,
                                               norm);
    };
    return {{measure(0, dim, VectorTools::L2_norm),
             measure(dim, 1, VectorTools::L2_norm),
             measure(dim + 1, 1, VectorTools::L2_norm),
             measure(0, dim, VectorTools::H1_seminorm),
             measure(dim + 1, 1, VectorTools::H1_seminorm)}};
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::output_results(const std::string &filename) const
  {
    SolidVelocity<dim> solid_velocity;
    DataOut<dim>       output;
    output.attach_dof_handler(dofs);
    std::vector<std::string> names(dim, "displacement");
    names.emplace_back("total_pressure");
    names.emplace_back("pore_pressure");
    using namespace DataComponentInterpretation;
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
      interpretations(dim, component_is_part_of_vector);
    interpretations.push_back(component_is_scalar);
    interpretations.push_back(component_is_scalar);
    output.add_data_vector(ghosted_state,
                           names,
                           DataOut<dim>::type_dof_data,
                           interpretations);

    if constexpr (dynamic)
      output.add_data_vector(ghosted_velocity, solid_velocity);

    Vector<float> material(domain->triangulation().n_active_cells());
    Vector<float> partition(domain->triangulation().n_active_cells());
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          material(cell->active_cell_index())  = cell->material_id();
          partition(cell->active_cell_index()) = cell->subdomain_id();
        }
    output.add_data_vector(material, "material_id");
    output.add_data_vector(partition, "subdomain");
    DataOutBase::VtkFlags flags;
    flags.time = current_time;
    output.set_flags(flags);
    output.build_patches(mapping());
    const auto path =
      std::filesystem::path(parameters.output_directory) / filename;
    output.write_vtu_in_parallel(path.string(), communicator);
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::check_boundaries() const
  {
    robin_detail::assert_disjoint_boundary_ids(parameters.robin_ids,
                                               parameters.displacement_ids,
                                               parameters.traction_ids,
                                               communicator);
    robin_detail::assert_disjoint_boundary_ids(parameters.traction_ids,
                                               parameters.displacement_ids,
                                               std::set<types::boundary_id>{},
                                               communicator);
    robin_detail::assert_disjoint_boundary_ids(parameters.flux_ids,
                                               parameters.pressure_ids,
                                               std::set<types::boundary_id>{},
                                               communicator);
    AssertThrow(
      !parameters.fix_pore_pressure || parameters.pressure_ids.empty(),
      ExcMessage(
        "A pore pressure gauge requires no prescribed pore pressure."));
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::initialize()
  {
    check_boundaries();
    domain->make_grid();
    dofs.reinit(domain->triangulation());
    setup(false);
    initialize_state();
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::initialize_state()
  {
    current_time = parameters.initial_time;
    update_constraints();
    const FunctionAtTime<dim> initial(parameters.initial, current_time);
    VectorTools::interpolate(mapping(), dofs, initial, state);
    constraints.distribute(state);
    ghosted_state = state;

    if constexpr (dynamic)
      {
        const FunctionAtTime<dim> initial_v(*parameters.initial_velocity,
                                            current_time);
        const VectorFunctionFromTensorFunctionObject<dim> extended(
          [&initial_v](const Point<dim> &point) {
            Tensor<1, dim> value;
            for (unsigned int d = 0; d < dim; ++d)
              value[d] = initial_v.value(point, d);
            return value;
          },
          0,
          dim + 2);
        VectorTools::interpolate(mapping(), dofs, extended, velocity);
        ghosted_velocity = velocity;
      }
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::run()
  {
    AssertThrow(parameters.final_time > parameters.initial_time,
                ExcMessage("Final time must exceed initial time."));
    check_boundaries();
    const auto disabled = [](const auto &limits) {
      return std::all_of(limits.begin(), limits.end(), [](const double limit) {
        return limit == 0.;
      });
    };
    AssertThrow(
      parameters.compute_errors || (disabled(parameters.minimum_rates) &&
                                    disabled(parameters.maximum_errors)),
      ExcMessage("Enable error computation to check rates or error limits."));
    domain->make_grid();

    const bool output_rank =
      Utilities::MPI::this_mpi_process(communicator) == 0;
    const bool write_series =
      parameters.write_vtu && parameters.output_every_n_steps > 0;
    const std::filesystem::path output_directory(parameters.output_directory);
    if (parameters.compute_errors || parameters.write_vtu)
      std::filesystem::create_directories(output_directory);
    std::ofstream table;
    if (output_rank && parameters.compute_errors)
      {
        const auto filename =
          std::filesystem::path(parameters.output_directory) /
          (parameters.output_name + "_convergence.csv");
        table.open(filename);
        AssertThrow(table, ExcMessage("Could not open the convergence table."));
        table
          << "cycle,cells,dofs,dt,iterations_max,wall_seconds,u_L2,pT_L2,p_L2,u_H1,p_H1,"
             "u_L2_rate,pT_L2_rate,p_L2_rate\n"
          << std::setprecision(12);
      }

    unsigned int          steps = parameters.time_steps;
    std::array<double, 5> previous{};
    std::array<double, 3> rates{};
    for (unsigned int cycle = 0; cycle < parameters.refinement_cycles; ++cycle)
      {
        if (cycle > 0 && parameters.refinement == "space")
          {
            if (domain->uses_fully_distributed_triangulation())
              {
                auto refined =
                  std::make_unique<Domain<dim>>(parameters.domain_parameters,
                                                communicator);
                refined->prepare_grid();
                refined->refinement_triangulation().refine_global(cycle);
                refined->finalize_grid();
                dofs.reinit(refined->triangulation());
                domain = std::move(refined);
              }
            else
              {
                dofs.clear();
                dynamic_cast<parallel::distributed::Triangulation<dim> &>(
                  domain->triangulation())
                  .refine_global(1);
              }
          }
        else if (cycle > 0 && parameters.refinement == "time")
          steps *= 2;

        const double start = MPI_Wtime();
        if (cycle == 0 || parameters.refinement == "space")
          {
            dofs.reinit(domain->triangulation());
            setup(true);
          }
        initialize_state();

        // Each refinement cycle starts a new physical time series.
        const std::string series_name =
          parameters.refinement_cycles == 1 ?
            parameters.output_name :
            parameters.output_name + "_cycle_" + std::to_string(cycle);
        std::vector<std::pair<double, std::string>> output_records;
        const auto write_step = [&](const unsigned int n) {
          const auto filename = series_name + "_" + std::to_string(n) + ".vtu";
          output_results(filename);
          if (output_rank)
            output_records.emplace_back(current_time, filename);
        };
        if (write_series)
          write_step(0);

        const double step =
          (parameters.final_time - parameters.initial_time) / steps;
        unsigned int iterations = 0;
        for (unsigned int n = 1; n <= steps; ++n)
          {
            current_time = n == steps ? parameters.final_time :
                                        parameters.initial_time + n * step;
            assemble_step(step);
            if constexpr (dynamic)
              velocity.block(0) = state.block(0);
            iterations = std::max(iterations, solve_step());
            if constexpr (dynamic)
              {
                velocity.block(0).sadd(-1. / step, 1. / step, state.block(0));
                ghosted_velocity = velocity;
              }
            if (write_series &&
                (n % parameters.output_every_n_steps == 0 || n == steps))
              write_step(n);
          }

        if (write_series)
          {
            unsigned int failed = 0;
            if (output_rank)
              {
                std::ofstream pvd(output_directory / (series_name + ".pvd"));
                pvd << std::setprecision(17);
                DataOutBase::write_pvd_record(pvd, output_records);
                pvd.close();
                failed = pvd.fail();
              }
            AssertThrow(Utilities::MPI::max(failed, communicator) == 0,
                        ExcMessage("Could not write the PVD time series."));
          }

        const auto   cells = domain->triangulation().n_global_active_cells();
        const double wall_time =
          Utilities::MPI::max(MPI_Wtime() - start, communicator);
        pcout << "Cycle " << cycle << ", cells " << cells << ", DoFs "
              << dofs.n_dofs() << ", dt " << step << ", max iterations "
              << iterations << ", wall time " << wall_time << " s" << std::endl;
        if (parameters.compute_errors)
          {
            const auto errors = compute_errors();
            if (cycle > 0)
              for (unsigned int i = 0; i < rates.size(); ++i)
                rates[i] = std::log2(previous[i] / errors[i]);
            previous = errors;
            if (output_rank)
              {
                table << cycle << ',' << cells << ',' << dofs.n_dofs() << ','
                      << step << ',' << iterations << ',' << wall_time;
                for (const auto error : errors)
                  table << ',' << error;
                for (const auto rate : rates)
                  table << ',' << rate;
                table << '\n';
              }
          }
        if (parameters.write_vtu && !write_series)
          output_results(parameters.output_name + "_" + std::to_string(cycle) +
                         ".vtu");
      }

    timer.print_summary();
    for (unsigned int i = 0; i < parameters.maximum_errors.size(); ++i)
      if (parameters.maximum_errors[i] > 0.)
        AssertThrow(previous[i] <= parameters.maximum_errors[i],
                    ExcMessage("The final L2 error for field " +
                               std::to_string(i) +
                               " exceeds the requested maximum."));
    for (unsigned int i = 0; i < rates.size(); ++i)
      if (parameters.minimum_rates[i] > 0.)
        AssertThrow(parameters.refinement_cycles > 1 &&
                      rates[i] >= parameters.minimum_rates[i],
                    ExcMessage("The final L2 convergence rate for field " +
                               std::to_string(i) +
                               " is below the requested minimum."));
  }

  template <int dim, bool dynamic>
  void
  BiotProblem<dim, dynamic>::update_linearization(const double   time,
                                                  Linearization &system) const
  {
    AssertThrow(dynamic && fe,
                ExcMessage("Initialize dynamic Biot before registering it."));
    if (system.state && system.time == time)
      return;

    system.time = numbers::signaling_nan<double>();

    // Duplicate the displacement partition for velocity. Physical test rows
    // are shifted by nu, leaving the first block for the kinematic equations.
    using Index        = types::global_dof_index;
    const Index nu     = block_sizes[0];
    const auto  column = [nu](const Index index) {
      return index < nu ? index : index + nu;
    };
    const auto         n = fe->n_dofs_per_cell();
    std::vector<Index> indices(n);
    const bool         rebuild = !system.state || !parameters.robin_ids.empty();
    if (rebuild)
      {
        auto partitions = owned_blocks;
        auto ghosts     = relevant_blocks;
        partitions.insert(partitions.begin(), owned_blocks.front());
        ghosts.insert(ghosts.begin(), relevant_blocks.front());
        IndexSet rows(dofs.n_dofs() + nu), local(rows.size());
        rows.add_indices(owned_blocks[0]);
        rows.add_indices(owned, nu);
        local.add_indices(relevant_blocks[0]);
        local.add_indices(relevant, nu);
        BlockDynamicSparsityPattern stiffness(ghosts), mass(ghosts);
        for (const auto i : owned_blocks[0])
          {
            stiffness.add(i, i);
            stiffness.add(i, nu + i);
            mass.add(i, i);
          }
        for (const auto &cell : dofs.active_cell_iterators())
          if (cell->is_locally_owned())
            {
              cell->get_dof_indices(indices);
              for (const auto i : indices)
                for (const auto j : indices)
                  {
                    stiffness.add(nu + i, column(j));
                    if (j < nu)
                      stiffness.add(nu + i, nu + j);
                    if ((i < nu && j < nu) ||
                        (i >= nu + block_sizes[1] && j >= nu + block_sizes[1]))
                      mass.add(nu + i, nu + j);
                  }
            }
        SparsityTools::distribute_sparsity_pattern(stiffness,
                                                   rows,
                                                   communicator,
                                                   local);
        SparsityTools::distribute_sparsity_pattern(mass,
                                                   rows,
                                                   communicator,
                                                   local);
        system.state = std::make_shared<MatrixType>();
        system.rate  = std::make_shared<MatrixType>();
        system.state->reinit(partitions, stiffness, communicator);
        system.rate->reinit(partitions, mass, communicator);
        system.load.reinit(partitions, communicator);
      }

    AffineConstraints<double> boundary, velocity_data;
    make_constraints(time, boundary);
    velocity_data.reinit(owned, relevant);
    DoFTools::make_hanging_node_constraints(dofs, velocity_data);
    for (const auto id : parameters.displacement_ids)
      {
        const FunctionAtTime<dim> data(
          select_function<dim>(parameters.velocity_boundary_by_id,
                               id,
                               *parameters.velocity_boundary),
          time);
        const VectorFunctionFromTensorFunctionObject<dim> extended(
          [&data](const Point<dim> &point) {
            Tensor<1, dim> value;
            for (unsigned int d = 0; d < dim; ++d)
              value[d] = data.value(point, d);
            return value;
          },
          0,
          dim + 2);
        VectorTools::interpolate_boundary_values(mapping(),
                                                 dofs,
                                                 id,
                                                 extended,
                                                 velocity_data,
                                                 fe->component_mask(
                                                   displacement));
      }
    velocity_data.close();
    // Expose the candidate boundary data to interactions on each field.
    // Displacement and velocity share indices but have different traces.
    Index offset = 0;
    for (unsigned int block = 0; block < block_sizes.size(); ++block)
      {
        IndexSet mask(dofs.n_dofs());
        mask.add_range(offset, offset + block_sizes[block]);
        if (block == 0)
          system.field_constraints[1] = velocity_data.get_view(mask);
        system.field_constraints[block == 0 ? 0 : block + 1] =
          boundary.get_view(mask);
        offset += block_sizes[block];
      }
    system.load = 0.;
    FEValues<dim>      values(mapping(),
                         *fe,
                         *quadrature,
                         update_values | update_gradients |
                           update_quadrature_points | update_JxW_values);
    FEFaceValues<dim>  faces(mapping(),
                            *fe,
                            *face_quadrature,
                            update_values | update_quadrature_points |
                              update_JxW_values);
    FullMatrix<double> stiffness(n, n), damping(n, n), mass(n, n);
    Vector<double>     load(n);
    unsigned int       invalid_robin = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          cell->get_dof_indices(indices);
          values.reinit(cell);
          const auto                id       = cell->material_id();
          const auto               &m        = parameters.material(id);
          const auto                fiber    = m.fiber();
          const auto                biot     = m.deviatoric_biot();
          const auto                mobility = m.mobility();
          const FunctionAtTime<dim> body(
            select_function<dim>(parameters.body_force_by_id,
                                 id,
                                 parameters.body_force),
            time);
          const FunctionAtTime<dim> source(
            select_function<dim>(parameters.source_by_id,
                                 id,
                                 parameters.source),
            time);
          load      = 0.;
          stiffness = 0.;
          damping   = 0.;
          mass      = 0.;
          for (const auto q : values.quadrature_point_indices())
            {
              const auto    &point  = values.quadrature_point(q);
              const double   weight = values.JxW(q);
              Tensor<1, dim> force;
              for (unsigned int d = 0; d < dim; ++d)
                force[d] = body.value(point, d);
              const double injection = source.value(point);
              for (unsigned int i = 0; i < n; ++i)
                {
                  const auto   w = values[displacement].value(i, q);
                  const double r = values[pore_pressure].value(i, q);
                  load(i) += weight * (force * w + injection * r);
                  if (!rebuild)
                    continue;
                  const auto e = values[displacement].symmetric_gradient(i, q);
                  const double z      = values[total_pressure].value(i, q);
                  const auto   grad_r = values[pore_pressure].gradient(i, q);
                  for (unsigned int j = 0; j < n; ++j)
                    {
                      const auto strain =
                        values[displacement].symmetric_gradient(j, q);
                      const double shear = 2. * (deviator(strain) * e);
                      const double axial = (fiber * strain) * (fiber * e);
                      const double p     = values[pore_pressure].value(j, q);
                      const double total = values[total_pressure].value(j, q);
                      stiffness(i, j) +=
                        weight *
                        (m.shear_modulus * shear + m.fiber_modulus * axial -
                         total * trace(e) - p * (biot * e) -
                         z * (trace(strain) +
                              m.bulk_compliance *
                                (total - m.biot_coefficient * p)) +
                         grad_r *
                           (mobility * values[pore_pressure].gradient(j, q)));
                      damping(i, j) +=
                        weight *
                        (m.shear_viscosity * shear + m.fiber_viscosity * axial -
                         z * m.bulk_compliance * m.bulk_viscosity *
                           trace(strain) +
                         r * (m.biot_coefficient * trace(strain) +
                              biot * strain));
                      mass(i, j) +=
                        weight *
                        (m.density * (w * values[displacement].value(j, q)) +
                         m.storage * r * p);
                    }
                }
            }
          invalid_robin |=
            assemble_boundary(cell, faces, time, -1., stiffness, load, nullptr);
          for (unsigned int i = 0; i < n; ++i)
            {
              const Index row = nu + indices[i];
              if (boundary.is_constrained(indices[i]))
                continue;
              system.load(row) += load(i);
              if (rebuild)
                for (unsigned int j = 0; j < n; ++j)
                  {
                    const auto index = indices[j];
                    if (stiffness(i, j) != 0.)
                      system.state->add(row, column(index), stiffness(i, j));
                    if (damping(i, j) != 0.)
                      system.state->add(row, nu + index, damping(i, j));
                    if (mass(i, j) != 0.)
                      system.rate->add(row, nu + index, mass(i, j));
                  }
            }
        }
    robin_detail::assert_valid_boundary_data(invalid_robin, communicator);
    if (rebuild)
      for (const auto i : owned_blocks[0])
        if (!boundary.is_constrained(i))
          {
            system.rate->add(i, i, 1.);
            system.state->add(i, nu + i, -1.);
          }

    for (const auto &line : boundary.get_lines())
      if (owned.is_element(line.index))
        {
          const auto  i    = line.index;
          const auto  row  = nu + i;
          const auto &data = i < nu ? velocity_data : boundary;
          system.load(row) += data.get_inhomogeneity(i);
          if (i < nu)
            system.load(i) += line.inhomogeneity;
          if (rebuild)
            {
              system.state->add(row, row, 1.);
              if (i < nu)
                system.state->add(i, i, 1.);
              for (const auto &entry : line.entries)
                {
                  system.state->add(row, nu + entry.first, -entry.second);
                  if (i < nu)
                    system.state->add(i, entry.first, -entry.second);
                }
            }
        }
    if (rebuild)
      {
        system.state->compress(VectorOperation::add);
        system.rate->compress(VectorOperation::add);
      }
    system.load.compress(VectorOperation::add);
    system.time = time;
  }
  template struct BiotMaterial<2>;
  template struct BiotMaterial<3>;
  template struct BiotParameters<2, false>;
  template struct BiotParameters<3, false>;
  template class BiotProblem<2, false>;
  template class BiotProblem<3, false>;
  template struct BiotParameters<2, true>;
  template struct BiotParameters<3, true>;
  template class BiotProblem<2, true>;
  template class BiotProblem<3, true>;
} // namespace ImmersX
