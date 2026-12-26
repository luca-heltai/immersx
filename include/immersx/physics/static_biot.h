// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_static_biot_h
#define immersx_static_biot_h

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/timer.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/solver_control.h>

#include <immersx/algebra/linear_algebra.h>
#include <immersx/core/domain.h>
#include <immersx/core/time_parameters.h>
#include <immersx/physics/modulated_parsed_function.h>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace ImmersX
{
  using namespace dealii;

  /** Coefficients of the small-strain, drained constitutive law. */
  template <int dim>
  struct BiotMaterial : ParameterAcceptor
  {
    explicit BiotMaterial(const std::string &section, bool dynamic = false);

    Tensor<1, dim>
    unit_axis(const Tensor<1, dim> &direction) const;
    SymmetricTensor<2, dim>
    fiber() const;
    SymmetricTensor<2, dim>
    deviatoric_biot() const;
    SymmetricTensor<2, dim>
    mobility() const;

    double         density         = 1.;
    double         shear_viscosity = 0.;
    double         fiber_viscosity = 0.;
    double         bulk_viscosity  = 0.;
    double         shear_modulus   = 1.;
    double         bulk_compliance = 1e-4;
    double         fiber_modulus   = 0.;
    Tensor<1, dim> fiber_direction;
    double         biot_coefficient    = 1.;
    double         biot_anisotropy     = 0.;
    double         storage             = 0.;
    double         transverse_mobility = 1.;
    double         axial_mobility      = 1.;
    Tensor<1, dim> hydraulic_direction;
  };

  /** Input for a mixed static or dynamic Biot problem. */
  template <int dim, bool dynamic>
  struct BiotParameters : ParameterAcceptor
  {
  private:
    // Per-ID overrides may be registered after other parameter acceptors.
    const std::string section_path;

  public:
    using ParsedFunction = ModulatedParsedFunction<dim>;
    using FunctionsById =
      std::map<unsigned int, std::unique_ptr<ParsedFunction>>;

    explicit BiotParameters(const std::string &section = dynamic ?
                                                           "Dynamic Biot/" :
                                                           "Static Biot/");

    const BiotMaterial<dim> &
    material(types::material_id id) const;

    DomainParameters<dim> domain_parameters;
    unsigned int          fe_degree            = 2;
    unsigned int          quadrature_order     = 0;
    unsigned int          refinement_cycles    = 1;
    std::string           refinement           = "space";
    double                initial_time         = 0.;
    double                final_time           = 1.;
    unsigned int          time_steps           = 1;
    bool                  fix_total_pressure   = false;
    bool                  fix_pore_pressure    = false;
    bool                  compute_errors       = false;
    bool                  write_vtu            = true;
    unsigned int          output_every_n_steps = 0;
    std::string           output_directory     = ".";
    std::string         output_name = dynamic ? "dynamic_biot" : "static_biot";
    std::vector<double> minimum_rates{0., 0., 0.};
    std::vector<double> maximum_errors{0., 0., 0.};

    std::set<types::boundary_id>              displacement_ids{0};
    std::set<types::boundary_id>              pressure_ids{0};
    std::set<types::boundary_id>              traction_ids;
    std::set<types::boundary_id>              flux_ids;
    std::set<types::boundary_id>              robin_ids;
    std::set<types::material_id>              rhs_material_ids;
    std::map<types::material_id, std::string> material_tags;

    BiotMaterial<dim>                                         default_material;
    std::map<std::string, std::unique_ptr<BiotMaterial<dim>>> materials;
    mutable ParsedFunction body_force, source, dirichlet, traction,
      outward_flux, robin_coefficient, robin_rhs, initial, exact;
    std::unique_ptr<ParsedFunction>      initial_velocity;
    std::unique_ptr<FixedStepParameters> fixed_step;
    std::vector<std::string>             fixed_initial_fields{"pore_pressure"};
    bool                                 write_balances = false;

    FunctionsById body_force_by_id, source_by_id, dirichlet_by_id,
      traction_by_id, flux_by_id, robin_coefficient_by_id, robin_rhs_by_id;
    unsigned int inner_max_iterations     = 80;
    double       inner_relative_tolerance = 0.05;
    unsigned int krylov_basis_size        = 60;
    mutable ParameterAcceptorProxy<ReductionControl> solver_control;
  };

  /**
   * Small-strain Biot consolidation with displacement, total pressure, and
   * pore pressure. The volume strain is constrained through total pressure.
   * Darcy flux follows from the pore pressure gradient.
   */
  template <int dim, bool dynamic>
  class BiotDiscretization
  {
  public:
    using VectorType = ImmersXLA::MPI::BlockVector;
    using MatrixType = ImmersXLA::MPI::BlockSparseMatrix;

    explicit BiotDiscretization(const BiotParameters<dim, dynamic> &parameters,
                                MPI_Comm communicator = MPI_COMM_WORLD);

    const auto &
    block_ownership() const
    {
      return owned_blocks;
    }
    const auto &
    block_relevance() const
    {
      return relevant_blocks;
    }
    const auto &
    native_constraints() const
    {
      return constraints;
    }

    const DoFHandler<dim> &
    dof_handler() const;
    const Mapping<dim> &
    mapping() const;
    const VectorType &
    solution() const;
    double
    time() const;

  protected:
    void
    setup();
    using OutputStep = std::function<void(unsigned int)>;
    void
    run_cycles(const std::function<void()> &initialize,
               const std::function<unsigned int(unsigned int,
                                                double,
                                                const OutputStep &,
                                                const std::string &)> &advance);
    void
    initialize_state();
    void
    check_boundaries() const;
    void
    make_constraints(double time, AffineConstraints<double> &result) const;
    unsigned int
    assemble_boundary(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      FEFaceValues<dim>                                    &face_values,
      double                                                time,
      double                                                flux_factor,
      FullMatrix<double>                                   &local_matrix,
      Vector<double>                                       &local_rhs,
      FullMatrix<double> *local_preconditioner) const;
    void
    update_constraints();
    std::array<double, 5>
    compute_errors() const;
    void
    output_results(const std::string &filename) const;

    const BiotParameters<dim, dynamic>  &parameters;
    MPI_Comm                             communicator;
    std::unique_ptr<Domain<dim>>         domain;
    DoFHandler<dim>                      dofs;
    std::unique_ptr<FESystem<dim>>       fe;
    std::unique_ptr<Quadrature<dim>>     quadrature;
    std::unique_ptr<Quadrature<dim - 1>> face_quadrature;
    const FEValuesExtractors::Vector     displacement{0};
    const FEValuesExtractors::Scalar total_pressure{dynamic ? 2 * dim : dim};
    const FEValuesExtractors::Scalar pore_pressure{(dynamic ? 2 * dim : dim) +
                                                   1};
    IndexSet                         owned, relevant;
    std::vector<IndexSet>            owned_blocks, relevant_blocks;
    std::vector<types::global_dof_index> block_sizes;
    AffineConstraints<double>            constraints;
    IndexSet                             inactive_dofs;
    VectorType                           state, ghosted_state;

    double             current_time = 0.;
    ConditionalOStream pcout;
    TimerOutput        timer;
  };

  template <int dim>
  using StaticBiotParameters = BiotParameters<dim, false>;
  template <int dim>
  using DynamicBiotParameters = BiotParameters<dim, true>;

  template <int dim>
  class StaticBiotProblem : public BiotDiscretization<dim, false>
  {
    using Base = BiotDiscretization<dim, false>;
    using Base::assemble_boundary;
    using Base::block_sizes;
    using Base::check_boundaries;
    using Base::communicator;
    using Base::constraints;
    using Base::current_time;
    using Base::displacement;
    using Base::dofs;
    using Base::domain;
    using Base::face_quadrature;
    using Base::fe;
    using Base::ghosted_state;
    using Base::initialize_state;
    using Base::make_constraints;
    using Base::owned;
    using Base::owned_blocks;
    using Base::parameters;
    using Base::pcout;
    using Base::pore_pressure;
    using Base::quadrature;
    using Base::relevant;
    using Base::relevant_blocks;
    using Base::run_cycles;
    using Base::setup;
    using Base::state;
    using Base::timer;
    using Base::total_pressure;
    using Base::update_constraints;

  public:
    using Base::Base;
    using Base::mapping;
    using typename Base::MatrixType;
    using typename Base::VectorType;


    void
    run();

  private:
    void
    setup_matrices();
    void
    assemble_step(double step);
    unsigned int
               solve_step();
    VectorType rhs;
    MatrixType matrix, preconditioner_matrix;
    std::unique_ptr<ImmersXLA::MPI::PreconditionAMG> elastic_amg, pressure_amg;
    std::unique_ptr<ImmersXLA::MPI::PreconditionJacobi> total_mass;
    double                                              matrix_step = 0.;
  };
} // namespace ImmersX
#endif
