/* ---------------------------------------------------------------------
 */
#ifndef immersx_coupled_elasticity_h
#define immersx_coupled_elasticity_h

#include <immersx/physics/elasticity.h>



namespace ImmersX
{
  template <int dim, int spacedim = dim>
  class CoupledElasticityProblem : public ElasticityProblem<dim, spacedim>
  {
  public:
    CoupledElasticityProblem(
      const ElasticityProblemParameters<dim, spacedim> &par);

    void
    run();
    void
    run_timestep0();
    void
    run_timestep();

    /** Solve at the supplied physical time, refreshing mechanical boundary
     * data and affine lifting when that time changes.
     *
     * In a dynamic run (initial and final time differ and every material has
     * a positive density) the tissue is advanced with Newmark steps instead.
     * The first call refines the mesh as in the static case and starts at the
     * static equilibrium of the current loads and wall data at
     * physical_time, at rest. Every later call takes one Newmark step and
     * must pass the previous time plus `Time step`. The multiplier imposes
     * the current wall data at the new time, so the run needs
     * `Pressure coupling = false`. As in static runs, point-coupling data are
     * not modulated in time by the inclusion `Boundary data`. Damping comes
     * from the Rayleigh coefficients and the viscosity of the materials.
     */
    void
    run_timestep(const double physical_time);

    /**
     * Compute the mean normal stress of the tissue on the vessel walls.
     *
     * The value is @f$\mathbf n\cdot\sigma\mathbf n@f$ with @f$\mathbf n@f$
     * pointing out of the vessel, so it is positive in tension; the physical
     * external pressure is its negative. The elastic material also fills the
     * vessels, so the multiplier traction is the jump
     * @f$\sigma^+\mathbf n-\sigma^-\mathbf n@f$ between the tissue and the
     * interior material. The interior term @f$\sigma^-_{nn}@f$ below adds back
     * the interior part. doc/concepts/vessel-pressure.md derives all formulas.
     *
     * The pressure is evaluated on physical wall samples with fixed overlap
     * flags @f$\chi@f$. Samples outside the bulk mesh contribute zero, and
     * every mean is normalized by the complete nominal wall or section. Every
     * selected multiplier mode enters the physical traction before its normal
     * component is taken.
     *
     * For point coupling the coefficients are forces. Inclusion k uses its
     * own multiplier block b(k), or its segment's block when clustering:
     * @f$\mathbf t_q=|S_k|^{-1}\sum_c\lambda_{b(k),c}
     * \boldsymbol\phi_c(q)@f$. The inclusion and vessel values are
     * @f[
     * p_k=\frac{\sum_{q\in S_k}w_q\chi_q\sigma_q}{|S_k|},\qquad
     * p_v=\frac{\sum_{k\in v}\sum_{q\in S_k}w_q\chi_q\sigma_q}
     *                 {\sum_{k\in v}|S_k|},\qquad
     * \sigma_q=\mathbf t_q\cdot\mathbf n_q+\sigma^-_{nn,q}.
     * @f]
     * On a complete circle with resolved Fourier products, only the radial
     * moments cos(theta) e_x and sin(theta) e_y survive, each with mean 1/2.
     * These have coefficient indices 3 and 7 in 3D, or 2 and 5 in 2D.
     * Their cancellation with other modes does not hold on a partial section.
     *
     * For tensor-product coupling, coefficients are traction densities:
     * @f$\mathbf t_{j\ell}=\sum_c\Lambda_c(s_j)
     * \boldsymbol\phi_c(j,\ell)@f$. First compute the covered-section mean
     * using all nominal section weights in its denominator:
     * @f[
     * p_{\rm cov}(s_j)=
     * \frac{\sum_\ell w_{j\ell}\chi_{j\ell}\sigma_{j\ell}}
     *      {\sum_\ell w_{j\ell}}.
     * @f]
     * The vessel value is the arc-length mean over the centerline, also for a
     * variable radius. If v_j are the representative quadrature weights, then
     * @f$p_v=\sum_{j\in\gamma_v}v_j p_{\rm cov}(s_j)/
     * \sum_{j\in\gamma_v}v_j@f$. The values stored per reduced support point
     * are coefficients of a scalar L2 projection with the nominal centerline
     * mass:
     * @f[
     * M_{ik}=\sum_jv_j\psi_i(s_j)\psi_k(s_j),\qquad
     * b_i=\sum_jv_j p_{\rm cov}(s_j)\psi_i(s_j),\qquad Mp=b.
     * @f]
     * Vessel values are stored in pressure_at_immersed_surface; inclusion
     * values or projected coefficients, one per support point, are stored in
     * vessel_pressure_pointwise.
     *
     * If ElasticityProblemParameters::remove_interior_stress_from_pressure
     * is true, @f$\sigma^-_{nn,q}=\overline K\bar a_n(s_q)/r(s_q)@f$, the mean
     * normal stress of the exact plane-strain interior solution for the
     * imposed wall displacement; otherwise it is zero.
     * Here @f$\overline K@f$ is the arithmetic mean of 2(lambda_L+mu_L) over
     * the located particles of the inclusion or reduced cell; it is zero when
     * there are no such particles. No default material is assigned outside.
     * The radius and mean radial datum use the nominal geometry. Point
     * coupling uses the full nominal rhs moments, averaged over a segment's
     * inclusions when clustering. Tensor coupling first projects the original
     * datum into the modal FE space using the full nominal Gram and rhs,
     * independently of overlap and without changing the accepted multiplier.
     * On a resolved circle the radial mean is
     * @f$\bar a_n=(a_d+a_{2d+1})/2@f$. Only these radial modes enter the
     * interior correction. A rigid translation contributes no interior
     * stress, including on a partial wall. The pointwise interior stress of
     * the other angular modes is not modelled.
     *
     * See doc/how-to/support-aware-weak-terms.md for the fixed quadrature
     * support and geometry convention.
     */
    void
    compute_pressure_at_immersed_surface();

    /**
     * Impose the radial wall displacement of each vessel, for example the one
     * computed by a 1D flow model.
     *
     * With point coupling, `new_data` has one value per vessel or one per
     * inclusion. With tensor-product coupling, it has one value per vessel;
     * the data then replace the `Reduced right hand side` expression in the
     * selected radial modes (indices spacedim and 2 spacedim + 1), as the
     * point-coupling data do. Empty data change nothing.
     */
    void
    update_vessel_radius_data(std::vector<double> new_data);

    /**
     * Impose radial wall displacements sampled along each vessel.
     *
     * `new_data` holds one cell-centred sample per cell of each vessel, one
     * vessel after the other. Samples are equally spaced in the normalized
     * vessel coordinate at positions (j + 1/2) / cells_per_vessel[v],
     * interpolated linearly between centres and extended constantly to the
     * vessel ends. Point coupling parameterizes each vessel from its first to
     * its last inclusion in the inclusions file. A vessel with a single
     * inclusion gets the mean of its samples. Tensor-product coupling uses arc
     * length along the reduced grid, from the end that lies in the first cell
     * of the reduced grid file (see make_vessel_index_of_a_cell()).
     */
    void
    update_vessel_radius_data(std::vector<double> new_data,
                              std::vector<int>    cells_per_vessel);

    /** Interpolate gathered wall pressures to equally spaced vessel samples.
     *
     * The pressure is given at the support points of the immersed geometry:
     * the inclusions with point coupling, the degrees of freedom along the
     * reduced grid with tensor-product coupling. With point coupling, pressure
     * holds one value per inclusion and each vessel is parameterized from its
     * first to its last inclusion. With tensor-product coupling,
     * vessel_pressure_pointwise holds one value per reduced support point and
     * samples run in arc length along the vessel as in
     * update_vessel_radius_data(). Samples are returned at cell centres. A
     * single pressure value is constant; a single requested sample receives
     * the vessel mean (the arc-length mean for tensor-product coupling). Each
     * vessel needs at least one sample. This function performs no MPI
     * operations and may run only on rank zero after the caller gathers the
     * pressure vector; with tensor-product coupling it uses the support point
     * positions stored by the last compute_pressure_at_immersed_surface().
     */
    std::vector<std::vector<double>>
      split_pressure_over_dofs(std::vector<int>, Vector<double>) const;

    /**
     * Fill vessel_index_of_a_cell from the "vessel_id" input file field and
     * set n_vessels(). Throws if the ids are not 0, 1, ..., n_vessels() - 1.
     *
     * Also parametrize each vessel by its normalized arc length along the
     * reduced grid, from 0 to 1. The cells of a vessel must form a single
     * chain. The vessel starts at the end that lies in the reduced cell with
     * the smallest CellId, i.e., in the first cell of the reduced grid file;
     * if both ends lie in one cell, at its first vertex.
     */
    void
    make_vessel_index_of_a_cell();

    /** Vessel id of each reduced cell, indexed by active_cell_index(). Entries
     * of cells not owned by this rank are numbers::invalid_unsigned_int. */
    const std::vector<unsigned int> &
    get_vessel_index_of_a_cell() const
    {
      return vessel_index_of_a_cell;
    }

    unsigned int
    n_vessels() const
    {
      if (!this->uses_tensor_product_coupling())
        return this->inclusions.get_n_vessels();
      else
        return n_vessels_from_input;
    };

    /**
     * Mean normal stress on the wall of each vessel, @f$p_v@f$, indexed by
     * vessel id. See compute_pressure_at_immersed_surface().
     */
    TrilinosWrappers::MPI::Vector pressure_at_immersed_surface;

    /**
     * Pressure at the support points of the immersed geometry. With point
     * coupling the support point is the inclusion: mean normal stress on the
     * wall of each inclusion, @f$p_k@f$, indexed by inclusion id. With
     * tensor-product coupling the support points are the degrees of freedom of
     * one multiplier component on the reduced grid: the coefficients of the L2
     * projection of @f$p(s)@f$ onto the scalar space of that component, one per
     * degree of freedom, in the order of the degrees of freedom of the first
     * component of the reduced DoFHandler. See
     * compute_pressure_at_immersed_surface().
     */
    TrilinosWrappers::MPI::Vector vessel_pressure_pointwise;

  private:
    /** Solve the static problem at physical_time, see run_timestep(). */
    void
    solve_static_timestep(const double physical_time);

    /** Start or advance a Newmark run to physical_time, see run_timestep().
     */
    void
    advance_newmark(const double physical_time);

    void
    refine_and_transfer_around_inclusions();

    void
    output_pressure_at_immersed_surface(bool) const;

    /** Pass the stored wall displacement samples to the tensor-product
     * coupling, which is rebuilt after mesh refinement. Collective. */
    void
    install_tensor_wall_data();

    std::vector<unsigned int> vessel_index_of_a_cell;

    /** Normalized arc length of the two vertices of a reduced cell. */
    struct ReducedCellArc
    {
      unsigned int    vessel;
      Point<spacedim> first_vertex;
      Point<spacedim> second_vertex;
      double          first_arc_length;
      double          second_arc_length;
    };

    /** Locally owned reduced cells, by global active cell index. */
    std::map<types::global_cell_index, ReducedCellArc> reduced_cell_arcs;

    /** The tensor_product_coupling_generation for which reduced_cell_arcs was
     * computed, 0 before the first computation. */
    unsigned int parametrized_coupling_generation = 0;

    /** Wall displacement samples of each vessel for tensor-product coupling,
     * empty until update_vessel_radius_data() is called. */
    std::vector<std::vector<double>> wall_displacement_samples;

    /** With tensor-product coupling, the support points of every reduced
     * cell, on every rank: entry of vessel_pressure_pointwise,
     * vessel and normalized arc length. A support point where vessels meet
     * appears once for each of them. */
    std::vector<std::size_t>  pressure_sample_entry;
    std::vector<unsigned int> pressure_sample_vessel;
    std::vector<double>       pressure_sample_arc_length;
    std::size_t               n_pressure_entries = 0;

    unsigned int n_vessels_from_input = 0;
    // unsigned int n_vessels;
  };

} // namespace ImmersX

#endif
