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

#include "biot_functions.h"

namespace ImmersX
{
  using namespace biot_detail;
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
        fixed_step =
          std::make_unique<FixedStepParameters>(section_path + "Fixed step");
        fixed_step->time_step_strategy = "trapezoidal";
        add_parameter("Write balances", write_balances);
        add_parameter(
          "Fixed initial fields",
          fixed_initial_fields,
          "Lock selected initial fields during the consistency solve.",
          prm,
          Patterns::List(
            Patterns::Selection(
              "displacement|velocity|total_pressure|pore_pressure"),
            0,
            4));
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
  BiotDiscretization<dim, dynamic>::BiotDiscretization(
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
  BiotDiscretization<dim, dynamic>::dof_handler() const
  {
    return dofs;
  }

  template <int dim, bool dynamic>
  const Mapping<dim> &
  BiotDiscretization<dim, dynamic>::mapping() const
  {
    return compatibility::linear_mapping<dim, dim>(fe->reference_cell());
  }

  template <int dim, bool dynamic>
  const typename BiotDiscretization<dim, dynamic>::VectorType &
  BiotDiscretization<dim, dynamic>::solution() const
  {
    return state;
  }

  template <int dim, bool dynamic>
  double
  BiotDiscretization<dim, dynamic>::time() const
  {
    return current_time;
  }

  template <int dim, bool dynamic>
  void
  BiotDiscretization<dim, dynamic>::setup()
  {
    const auto reference =
      detail::uniform_reference_cell(domain->triangulation());
    AssertThrow(reference.has_value(),
                ExcMessage("The Biot mesh has no cells."));
    const auto         degree  = parameters.fe_degree;
    const unsigned int vectors = dynamic ? 2 * dim : dim;
    if (reference->is_hyper_cube())
      fe = std::make_unique<FESystem<dim>>(FE_Q<dim>(degree),
                                           vectors,
                                           FE_Q<dim>(degree - 1),
                                           2);
    else if (reference->is_simplex())
      fe = std::make_unique<FESystem<dim>>(FE_SimplexP<dim>(degree),
                                           vectors,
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
    std::vector<unsigned int> components(vectors + 2, 0);
    if constexpr (dynamic)
      std::fill(components.begin() + dim, components.begin() + vectors, 1);
    components[vectors]     = dynamic ? 2 : 1;
    components[vectors + 1] = dynamic ? 3 : 2;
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

    ghosted_state.reinit(owned_blocks, relevant_blocks, communicator);
  }
  template <int dim>
  void
  StaticBiotProblem<dim>::setup_matrices()
  {
    rhs.reinit(owned_blocks, communicator);
    std::vector<unsigned int> components(dim + 2, 0);
    components[dim]     = 1;
    components[dim + 1] = 2;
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
  BiotDiscretization<dim, dynamic>::update_constraints()
  {
    make_constraints(current_time, constraints);
  }

  template <int dim, bool dynamic>
  void
  BiotDiscretization<dim, dynamic>::make_constraints(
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
            time,
            dynamic);
          VectorTools::interpolate_boundary_values(
            mapping(), dofs, id, function, result, field.second);
        }
    const auto total_offset = block_sizes[0] + (dynamic ? block_sizes[1] : 0);
    if (parameters.fix_total_pressure && relevant.is_element(total_offset))
      result.constrain_dof_to_zero(total_offset);
    const auto pore_offset = total_offset + block_sizes[dynamic ? 2 : 1];
    if (parameters.fix_pore_pressure && relevant.is_element(pore_offset))
      result.constrain_dof_to_zero(pore_offset);
    for (const auto i : inactive_dofs)
      {
        if (!result.is_constrained(i))
          result.constrain_dof_to_zero(i);
        else
          result.set_inhomogeneity(i, 0.);
      }
    result.close();
  }
  template <int dim>
  void
  StaticBiotProblem<dim>::assemble_step(const double step)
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
          values[total_pressure].get_function_values(ghosted_state, old_total);
          values[pore_pressure].get_function_values(ghosted_state, old_pore);
          values[displacement].get_function_symmetric_gradients(ghosted_state,
                                                                old_strain);

          cell->get_dof_indices(indices);
          const bool needs_lifting = std::any_of(
            indices.begin(), indices.end(), [this](const auto index) {
              return constraints.is_inhomogeneously_constrained(index);
            });

          const auto   id           = cell->material_id();
          const auto  &material     = parameters.material(id);
          const auto   fiber        = material.fiber();
          const auto   biot         = material.deviatoric_biot();
          const auto   mobility     = material.mobility();
          const double alpha        = material.biot_coefficient;
          const double chi          = material.bulk_compliance;
          const double two_mu       = 2. * material.shear_modulus;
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
              old_content += alpha * chi * (alpha * old_pore[q] - old_total[q]);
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
                    (force * test.value - content_rhs * test.pore) *
                    values.JxW(q);
                  if (rebuild || needs_lifting)
                    for (unsigned int j = 0; j < n; ++j)
                      {
                        const auto  &trial = shape[j];
                        const double stiffness =

                          two_mu * (trial.strain * test.strain) +
                          material.fiber_modulus * trial.fiber_strain *
                            test.fiber_strain;
                        const double darcy =
                          step * ((mobility * trial.pore_gradient) *
                                  test.pore_gradient);
                        const double volume_content =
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
  BiotDiscretization<dim, dynamic>::assemble_boundary(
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

  template <int dim>
  unsigned int
  StaticBiotProblem<dim>::solve_step()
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
  BiotDiscretization<dim, dynamic>::compute_errors() const
  {
    const FunctionAtTime<dim> exact(parameters.exact, current_time, dynamic);
    const auto                measure = [&](const unsigned int          first_component,
                             const unsigned int          n_components,
                             const VectorTools::NormType norm) {
      const ComponentSelectFunction<dim> weight(
        std::make_pair(first_component, first_component + n_components),
        fe->n_components());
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
             measure(total_pressure.component, 1, VectorTools::L2_norm),
             measure(pore_pressure.component, 1, VectorTools::L2_norm),
             measure(0, dim, VectorTools::H1_seminorm),
             measure(pore_pressure.component, 1, VectorTools::H1_seminorm)}};
  }

  template <int dim, bool dynamic>
  void
  BiotDiscretization<dim, dynamic>::output_results(
    const std::string &filename) const
  {
    DataOut<dim> output;
    output.attach_dof_handler(dofs);
    std::vector<std::string> names(dim, "displacement");
    if constexpr (dynamic)
      names.insert(names.end(), dim, "velocity");
    names.emplace_back("total_pressure");
    names.emplace_back("pore_pressure");
    using namespace DataComponentInterpretation;
    std::vector<
      dealii::DataComponentInterpretation::DataComponentInterpretation>
      interpretations(fe->n_components() - 2, component_is_part_of_vector);
    interpretations.push_back(component_is_scalar);
    interpretations.push_back(component_is_scalar);
    output.add_data_vector(ghosted_state,
                           names,
                           DataOut<dim>::type_dof_data,
                           interpretations);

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
  BiotDiscretization<dim, dynamic>::check_boundaries() const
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
  BiotDiscretization<dim, dynamic>::initialize_state()
  {
    current_time = parameters.initial_time;
    update_constraints();
    const FunctionAtTime<dim> initial(parameters.initial,
                                      current_time,
                                      dynamic,
                                      parameters.initial_velocity.get());
    VectorTools::interpolate(mapping(), dofs, initial, state);
    if constexpr (dynamic)
      {
        const auto &locked = parameters.fixed_initial_fields;
        const std::array<std::string, 4> names = {
          {"displacement", "velocity", "total_pressure", "pore_pressure"}};
        unsigned int incompatible = 0;
        for (const auto &line : constraints.get_lines())
          if (owned.is_element(line.index) && line.entries.empty())
            {
              const auto block =
                state.get_block_indices().global_to_local(line.index).first;
              if (std::find(locked.begin(), locked.end(), names[block]) !=
                    locked.end() &&
                  std::abs(state(line.index) - line.inhomogeneity) >
                    1.e-10 * (1. + std::abs(line.inhomogeneity)))
                incompatible = 1;
            }
        AssertThrow(
          !Utilities::MPI::max(incompatible, communicator),
          ExcMessage(
            "Fixed initial fields disagree with prescribed boundary or gauge data."));
      }
    constraints.distribute(state);
    ghosted_state = state;
  }
  template <int dim>
  void
  StaticBiotProblem<dim>::run()
  {
    run_cycles([this]() { setup_matrices(); },
               [this](unsigned int steps,
                      double       step,
                      const auto  &write_step,
                      const std::string &) {
                 unsigned int iterations = 0;
                 for (unsigned int n = 1; n <= steps; ++n)
                   {
                     current_time = n == steps ?
                                      parameters.final_time :
                                      parameters.initial_time + n * step;
                     assemble_step(step);
                     iterations = std::max(iterations, solve_step());
                     write_step(n);
                   }
                 return iterations;
               });
  }

  template <int dim, bool dynamic>
  void
  BiotDiscretization<dim, dynamic>::run_cycles(
    const std::function<void()>                            &initialize,
    const std::function<unsigned int(unsigned int,
                                     double,
                                     const OutputStep &,
                                     const std::string &)> &advance)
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
    if (parameters.compute_errors || parameters.write_vtu ||
        parameters.write_balances)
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

    unsigned int steps     = parameters.time_steps;
    double       fixed_dt  = 0.;
    bool         refine_dt = parameters.refinement == "time";
    if constexpr (dynamic)
      {
        const auto &fixed = *parameters.fixed_step;
        refine_dt |= fixed.refine_time_step;
        if (fixed.time_step_policy == "fixed")
          {
            AssertThrow(fixed.time_step > 0.,
                        ExcMessage("Positive time step required."));
            fixed_dt = fixed.time_step;
          }
        else if (fixed.number_of_steps)
          steps = fixed.number_of_steps;
      }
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
        if (cycle > 0 && refine_dt)
          {
            if (fixed_dt > 0.)
              fixed_dt *= .5;
            else
              steps *= 2;
          }
        if (fixed_dt > 0.)
          {
            const double count =
              (parameters.final_time - parameters.initial_time) / fixed_dt;
            steps = std::max(1., std::ceil(count - 1.e-14 * count));
          }

        const double start = MPI_Wtime();
        if (cycle == 0 || parameters.refinement == "space")
          {
            dofs.reinit(domain->triangulation());
            setup();
          }
        initialize_state();
        initialize();

        // Each refinement cycle starts a new physical time series.
        const std::string series_name =
          parameters.refinement_cycles == 1 ?
            parameters.output_name :
            parameters.output_name + "_cycle_" + std::to_string(cycle);
        std::vector<std::pair<double, std::string>> output_records;
        const auto write_step = [&](const unsigned int n) {
          if (!write_series ||
              (n % parameters.output_every_n_steps != 0 && n != steps))
            return;
          const auto filename = series_name + "_" + std::to_string(n) + ".vtu";
          output_results(filename);
          if (output_rank)
            output_records.emplace_back(current_time, filename);
        };
        if (write_series)
          write_step(0);

        const double step =
          fixed_dt > 0. ?
            fixed_dt :
            (parameters.final_time - parameters.initial_time) / steps;
        const unsigned int iterations =
          advance(steps, step, write_step, series_name);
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

  template struct BiotMaterial<2>;
  template struct BiotMaterial<3>;
  template struct BiotParameters<2, false>;
  template struct BiotParameters<3, false>;
  template struct BiotParameters<2, true>;
  template struct BiotParameters<3, true>;
  template class BiotDiscretization<2, false>;
  template class BiotDiscretization<3, false>;
  template class BiotDiscretization<2, true>;
  template class BiotDiscretization<3, true>;
  template class StaticBiotProblem<2>;
  template class StaticBiotProblem<3>;
} // namespace ImmersX
