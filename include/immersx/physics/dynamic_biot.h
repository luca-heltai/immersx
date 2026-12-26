// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_dynamic_biot_h
#define immersx_dynamic_biot_h
#include <immersx/core/contributor.h>
#include <immersx/physics/static_biot.h>

#include <map>
#include <optional>
namespace ImmersX
{
  template <int dim>
  struct BiotPreconditioner;
  /** Kelvin-Voigt skeleton with inertia and a Darcy fluid. */
  template <int dim>
  class DynamicBiotProblem : public BiotDiscretization<dim, true>
  {
    using Base = BiotDiscretization<dim, true>;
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
    using Base::output_results;

    using typename Base::MatrixType;
    using typename Base::VectorType;

    /** Exclude an x-aligned cylinder through a Cartesian tissue mesh.
     * Configure before initialize(). The area of the fixed reference lumen
     * sets the cut geometry throughout the integration.
     */
    void
    exclude_cylinder(const Point<dim> &axis, double radius, double penalty);

    /** Update the native state after an integrator accepts a coupled step. */
    void
    accept_state(const VectorType &solution,
                 const VectorType &rate,
                 double            time);


    void
    run();
    void
    initialize();
    const auto &
    solid_velocity() const
    {
      return state.block(1);
    }
    const VectorType &
    initial_rate() const
    {
      return rates;
    }
    /** Native rows are kinematics, momentum, volume constraint and fluid mass.
     * Each new Jacobian owns its entries for the lifetime of retained solves.
     */
    struct Linearization
    {
      std::shared_ptr<MatrixType>              state, rate;
      std::array<AffineConstraints<double>, 4> field_constraints;
      VectorType                               load;
      double                                   time    = 0.;
      bool                                     enforce = true;
    };

    void
    update_linearization(double         time,
                         Linearization &system,
                         bool           enforce = true) const;



  private:
    friend struct BiotPreconditioner<dim>;
    struct ExcludedCylinder
    {
      Point<dim>                        axis;
      double                            radius;
      double                            penalty;
      std::map<CellId, Quadrature<dim>> quadratures;
    };

    std::optional<ExcludedCylinder> lumen;

    void
    setup_excluded_cylinder();

    const Quadrature<dim> *
    tissue_quadrature(
      const typename DoFHandler<dim>::active_cell_iterator &cell) const;

    bool
    ghost_penalty_face(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      unsigned int                                          face) const;

    using GhostEntry = std::function<
      void(types::global_dof_index, types::global_dof_index, double, double)>;
    void
    visit_ghost_penalty(const GhostEntry &entry) const;

    void
    initialize_consistent();
    void
                                     write_balance(std::ostream &,
                                                   Linearization &,
                                                   double,
                                                   double,
                                                   const VectorType &,
                                                   const VectorType &) const;
    VectorType                       rates;
    const FEValuesExtractors::Vector velocity{dim};
  };
  /** Build a triangular inverse for the adapter's weighted Jacobian. */
  template <int dim>
  struct BiotPreconditioner
  {
    using Action =
      typename SemidiscreteBuilder<ImmersXLA::MPI::Vector>::GroupAction;
    static Action
    build(const DynamicBiotProblem<dim>                         &problem,
          const typename DynamicBiotProblem<dim>::Linearization &system,
          double                                                 weight);
  };
} // namespace ImmersX
#endif
