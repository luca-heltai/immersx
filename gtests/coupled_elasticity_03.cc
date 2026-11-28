#include <gtest/gtest.h>
#include <immersx/physics/vessel_elasticity.h>

#include <cstddef>

using namespace ImmersX;
#include <immersx/io/utils.h>
#include <immersx/physics/elasticity_problem_parameters.h>
#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <regex>
#include <sstream>

#include "test_paths.h"

// Tests of VesselElasticityProblem::update_vessel_radius_data() and
// split_pressure_over_dofs() on a straight cylinder along x embedded in
// a cube. The setup is the one of
// coupled_elasticity_02.cc. The reduced grids and inclusion files are
// generated in the test output directory.
#ifdef DEAL_II_WITH_VTK

using namespace dealii;

namespace
{
  using Overrides = std::vector<std::pair<std::string, std::string>>;

  // Write `content` below the test output directory and return the file name.
  // Rank 0 writes a temporary file and renames it, so that test processes
  // running at the same time never read a partially written file.
  std::string
  input_file(const std::string &name, const std::string &content)
  {
    const auto filename =
      TestPaths::output_path("gtests/data/coupled_elasticity_03/" + name);
    if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      {
        std::filesystem::create_directories(filename.parent_path());
        auto temporary = filename;
        temporary += "." + std::to_string(::getpid());
        std::ofstream(temporary) << content;
        std::filesystem::rename(temporary, filename);
      }
    MPI_Barrier(MPI_COMM_WORLD);
    return filename.string();
  }

  // Reduced grid on the x axis with one cell between consecutive `vertices`.
  // Cell i has vessel id vessel_ids[i], and every vertex has displacement 0.1.
  std::string
  reduced_grid(const std::string               &name,
               const std::vector<double>       &vertices,
               const std::vector<unsigned int> &vessel_ids)
  {
    AssertDimension(vertices.size(), vessel_ids.size() + 1);
    const auto         n_cells = vessel_ids.size();
    std::ostringstream vtk;
    vtk << "# vtk DataFile Version 3.0\n"
        << "reduced grid\n"
        << "ASCII\n"
        << "DATASET UNSTRUCTURED_GRID\n"
        << "POINTS " << vertices.size() << " double\n";
    for (const double x : vertices)
      vtk << x << " 0 0\n";
    vtk << "CELLS " << n_cells << " " << 3 * n_cells << "\n";
    for (unsigned int i = 0; i < n_cells; ++i)
      vtk << "2 " << i << " " << i + 1 << "\n";
    vtk << "CELL_TYPES " << n_cells << "\n";
    for (unsigned int i = 0; i < n_cells; ++i)
      vtk << "3\n";
    vtk << "POINT_DATA " << vertices.size() << "\n"
        << "SCALARS displacement float\n"
        << "LOOKUP_TABLE default\n";
    for (unsigned int i = 0; i < vertices.size(); ++i)
      vtk << "0.1\n";
    vtk << "CELL_DATA " << n_cells << "\n"
        << "SCALARS vessel_id int\n"
        << "LOOKUP_TABLE default\n";
    for (const auto id : vessel_ids)
      vtk << id << "\n";
    return input_file(name + ".vtk", vtk.str());
  }

  // One cell from x = 1 to x = -1 with vessel id 0.
  std::string
  single_cell_grid()
  {
    return reduced_grid("single_cell", {1., -1.}, {0});
  }

  // `n_inclusions` point inclusions of equal length covering x in [-1, 1]
  // (for 50: centered at -0.98, -0.94, ..., 0.98), split into `n_vessels`
  // consecutive vessels of equal size. Each line is cx, cy, cz, dx, dy, dz, r,
  // vessel id.
  std::string
  inclusions_file(const unsigned int n_vessels,
                  const unsigned int n_inclusions = 50)
  {
    const double       length = 2. / n_inclusions;
    std::ostringstream text;
    for (unsigned int i = 0; i < n_inclusions; ++i)
      text << -1. + (i + 0.5) * length << " 0 0 " << length << " 0 0 0.2 "
           << i * n_vessels / n_inclusions << "\n";
    return input_file("inclusions_" + std::to_string(n_vessels) + "_" +
                        std::to_string(n_inclusions) + ".txt",
                      text.str());
  }

  // The inclusions of inclusions_file(), with inclusions 0-48 in vessel 0 and
  // inclusion 49 alone in vessel 1.
  std::string
  inclusions_file_with_single_inclusion_vessel()
  {
    std::ostringstream text;
    for (unsigned int i = 0; i < 50; ++i)
      text << -0.98 + 0.04 * i << " 0 0 0.04 0 0 0.2 " << (i == 49 ? 1 : 0)
           << "\n";
    return input_file("inclusions_single_inclusion_vessel.txt", text.str());
  }

  // Parameters of the cylinder with point coupling, using the inclusions of
  // inclusions_file(1), or with tensor-product coupling. Each "set <key> = ..."
  // entry listed in `overrides` is replaced by "set <key> = <value>". The inner
  // displacement solve needs more than the default 100 iterations on locally
  // refined meshes and on two ranks.
  std::string
  parameters(const bool         point_coupling,
             const std::string &reduced_grid,
             const std::string &input_file_fields,
             const Overrides   &overrides = {})
  {
    const std::string name = point_coupling ? "point" : "tensor";
    std::string       text = R"(
      set dimension               = 3
      set space dimension         = 3
      set reduced dimension       = 1
      set cross section dimension = 2
      subsection Immersed Problem
        set Coupling type                      = @COUPLING@
        set Dirichlet boundary ids             = 2,3,4,5
        set FE degree                          = 1
        set Initial refinement                 = 2
        set Normal flux boundary ids           = 0,1
        set Output directory                   = @TEST_OUTPUT_DIR@/gtests/data/coupled_elasticity_03_@NAME@
        set Output name                        = coupled_elasticity_03_@NAME@
        set Output pressure                    = true
        set Output results also before solving = false
        set Pressure coupling                  = false
        set Remove interior stress from pressure = true
        set Weak Dirichlet penalty coefficient = 1000
        subsection Grid generation
          set Domain type              = generate
          set Grid generator           = hyper_cube
          set Grid generator arguments = -1:1:true
          set Triangulation type       = distributed
          set Grid scale               = 1
        end
        subsection Immersed inclusions
          set Bounding boxes extraction level   = 0
          set Cluster inclusions with segments  = @CLUSTER@
          set Inclusions file                   = @INCLUSIONS_FILE@
          set Inclusions refinement             = 100
          set Number of fourier coefficients    = 2
          set Reference inclusion data          = @REFERENCE_DATA@
          set Selection of Fourier coefficients = @SELECTION@
          subsection Boundary data
            set Function expression = 0; 0; 0
          end
        end
        subsection Material properties
          subsection default
            set Density        = 0
            set Lame lambda    = 1
            set Lame mu        = 1
            set Rayleigh alpha = 0
            set Rayleigh beta  = 0
            set Viscosity eta  = 0
          end
        end
        subsection Refinement and remeshing
          set Maximum number of cells     = 2000000
          set Number of refinement cycles = 1
          set Refinement fraction         = 1
          set Strategy                    = global
        end
      end
      subsection Tensor product coupling
        subsection Cross section
          set Geometry type            = hyper_ball
          set Maximum basis degree     = 1
          set Refinement level         = 1
          set Selected modes           = 3, 7
        end
        subsection Particle coupling
          set RTree extraction level = 1
        end
        subsection Representative domain
          set Finite element degree            = 1
          set Input file fields                = @FIELDS@
          set Number of quadrature points      = 3
          set Number of quadrature repetitions = @REPETITIONS@
          set Quadrature type                  = gauss
          set Reduced grid name                = @GRID@
          set Reduced right hand side          = 0.1; 0.1
          set Thickness                        = 0.2
        end
      end
      subsection Solvers
        subsection Displacement
          set Max steps = 1000
        end
      end
    )";

    const auto replace = [&text](const std::string &token,
                                 const std::string &value) {
      for (std::size_t pos = 0;
           (pos = text.find(token, pos)) != std::string::npos;
           pos += value.size())
        text.replace(pos, token.size(), value);
    };
    replace("@COUPLING@", point_coupling ? "Point" : "TensorProduct");
    replace("@NAME@", name);
    replace("@CLUSTER@", point_coupling ? "true" : "false");
    replace("@INCLUSIONS_FILE@", point_coupling ? inclusions_file(1) : "");
    replace("@REFERENCE_DATA@", point_coupling ? "0,0,0,0.1,0,0,0,0.1,0" : "");
    replace("@SELECTION@", point_coupling ? "3,7" : "");
    replace("@REPETITIONS@", point_coupling ? "4" : "8");
    replace("@FIELDS@", input_file_fields);
    replace("@GRID@", reduced_grid);

    for (const auto &[key, value] : overrides)
      {
        const std::regex entry("set " + key + R"(\s*=[^\n]*)");
        EXPECT_TRUE(std::regex_search(text, entry)) << key;
        text = std::regex_replace(text, entry, "set " + key + " = " + value);
      }
    return TestPaths::expand_configured_paths(text);
  }

  // Point inclusions along x: inclusions 0-24 belong to vessel 0 and
  // inclusions 25-49 to vessel 1. Inclusions are not clustered, so each one
  // owns its own multiplier dofs.
  std::string
  point_parameters(const Overrides &overrides = {})
  {
    Overrides all = {{"Inclusions file", inclusions_file(2)},
                     {"Cluster inclusions with segments", "false"}};
    all.insert(all.end(), overrides.begin(), overrides.end());
    return parameters(true, single_cell_grid(), "displacement", all);
  }

  // Declare the parameters, read them from `text`, and pass the problem to
  // `test`. The problem is built before parsing, as in app_coupled_elasticity,
  // so that its Inclusions member reads its parameters too.
  void
  with_problem(const std::string                                       &text,
               const std::function<void(VesselElasticityProblem<3> &)> &test)
  {
    ParameterAcceptor::clear();
    ElasticityProblemParameters<3> par;
    VesselElasticityProblem<3>     problem(par);
    initialize_parameters();
    ParameterAcceptor::prm.parse_input_from_string(text);
    ParameterAcceptor::parse_all_parameters();
    test(problem);
  }

  // All entries of a distributed vector, on every rank.
  std::vector<double>
  gather(const TrilinosWrappers::MPI::Vector &v)
  {
    std::vector<double> local(v.size(), 0.);
    for (const auto i : v.locally_owned_elements())
      local[i] = v[i];
    std::vector<double> values(v.size(), 0.);
    Utilities::MPI::sum(local, MPI_COMM_WORLD, values);
    return values;
  }

  // Value at normalized position s of samples placed equally from the first
  // to the last inclusion of a vessel, interpolated linearly.
  double
  interpolated_sample(const std::vector<double> &samples, const double s)
  {
    if (samples.size() == 1)
      return samples[0];
    const double x = std::clamp(s, 0., 1.) * (samples.size() - 1.);
    const auto   j =
      std::min(static_cast<std::size_t>(std::floor(x)), samples.size() - 2);
    const double w = x - static_cast<double>(j);
    return (1 - w) * samples[j] + w * samples[j + 1];
  }

  // Value at normalized position s of samples placed at cell centres and
  // extended constantly to the vessel ends.
  double
  interpolated_cell_samples(const std::vector<double> &samples, const double s)
  {
    if (samples.size() == 1)
      return samples[0];
    const double x = std::clamp(s, 0., 1.) * samples.size() - 0.5;
    if (x <= 0.)
      return samples.front();
    if (x >= samples.size() - 1)
      return samples.back();
    const auto   j = static_cast<std::size_t>(std::floor(x));
    const double w = x - static_cast<double>(j);
    return (1 - w) * samples[j] + w * samples[j + 1];
  }

  // Set the pressure of inclusion i to pressure(i), for the 50 inclusions of
  // point_parameters().
  void
  set_vessel_pressure_pointwise(VesselElasticityProblem<3>            &problem,
                                const std::function<double(unsigned)> &pressure)
  {
    auto &by_inclusion = problem.vessel_pressure_pointwise;
    by_inclusion.reinit(Utilities::MPI::create_evenly_distributed_partitioning(
                          MPI_COMM_WORLD, 50),
                        MPI_COMM_WORLD);
    for (const auto i : by_inclusion.locally_owned_elements())
      by_inclusion[i] = pressure(i);
    by_inclusion.compress(VectorOperation::insert);
  }
} // namespace

// -----------------------------------------------------------------------------
// update_vessel_radius_data(new_data)
// -----------------------------------------------------------------------------

// One value per vessel is assigned to all inclusions of that vessel.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataPerVesselPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    ASSERT_NO_THROW(problem.update_vessel_radius_data({0.3, 0.7}));
    for (unsigned int i = 0; i < 50; ++i)
      EXPECT_DOUBLE_EQ(problem.inclusions.inclusions_data[i][3],
                       i < 25 ? 0.3 : 0.7)
        << "inclusion " << i;
  });
}

// One value per inclusion is assigned to that inclusion.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataPerInclusionPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    std::vector<double> new_data(50);
    for (unsigned int i = 0; i < new_data.size(); ++i)
      new_data[i] = 0.01 * (i + 1);
    ASSERT_NO_THROW(problem.update_vessel_radius_data(new_data));
    for (unsigned int i = 0; i < 50; ++i)
      EXPECT_DOUBLE_EQ(problem.inclusions.inclusions_data[i][3], new_data[i])
        << "inclusion " << i;
  });
}

// The value is a radial displacement: it is written to the cos(theta) mode of
// the first component and to the sin(theta) mode of the second component, the
// indices 3 and 7 of the selection, and every other coefficient is zero.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataWritesRadialModePoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    ASSERT_NO_THROW(problem.update_vessel_radius_data({0.3, 0.7}));
    for (unsigned int i = 0; i < 50; ++i)
      {
        const auto  &data     = problem.inclusions.inclusions_data[i];
        const double expected = i < 25 ? 0.3 : 0.7;
        ASSERT_GT(data.size(), 7u) << "inclusion " << i;
        for (unsigned int k = 0; k < data.size(); ++k)
          EXPECT_DOUBLE_EQ(data[k], (k == 3 || k == 7) ? expected : 0.)
            << "inclusion " << i << ", coefficient " << k;
      }
  });
}

// An empty vector leaves the data unchanged.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataEmptyPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    const auto before = problem.inclusions.inclusions_data;
    ASSERT_NO_THROW(problem.update_vessel_radius_data({}));
    EXPECT_EQ(problem.inclusions.inclusions_data, before);
  });
}

// A size that is neither the number of vessels nor the number of inclusions
// is rejected, and the data is left unchanged.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataWrongSizePoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    const auto before = problem.inclusions.inclusions_data;
    EXPECT_ANY_THROW(problem.update_vessel_radius_data({0.1, 0.2, 0.3}));
    EXPECT_EQ(problem.inclusions.inclusions_data, before);
  });
}

// The updated data reaches the solve. The problem is linear in the boundary
// data, so doubling the radial displacement from 0.1 to 0.2 doubles the
// pressure of each vessel. From cycle 1 on, run_timestep() only reassembles
// the coupling right-hand side, which is where the new data is read.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataChangesPressurePoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    problem.run_timestep();
    const auto before = gather(problem.pressure_at_immersed_surface);

    ASSERT_NO_THROW(problem.update_vessel_radius_data({0.2, 0.2}));
    problem.run_timestep();
    const auto after = gather(problem.pressure_at_immersed_surface);

    ASSERT_EQ(before.size(), 2u);
    ASSERT_EQ(after.size(), 2u);
    for (unsigned int v = 0; v < 2; ++v)
      {
        ASSERT_NE(before[v], 0.0) << "vessel " << v;
        EXPECT_NEAR(after[v], 2 * before[v], 1e-6 * std::abs(before[v]))
          << "vessel " << v;
      }
  });
}

// The first timestep with Strategy = inclusions refines the inclusion cells and
// two layers of vertex neighbours around them. The neighbours owned by another
// rank must be refined too, so the number of cells does not depend on the
// partition. The initial mesh has 8^3 cells, which the region does not cover.
TEST(CoupledElasticity, BOTH_RefinementAroundInclusionsPoint)
{
  with_problem(point_parameters(
                 {{"Strategy", "inclusions"}, {"Initial refinement", "3"}}),
               [](auto &problem) {
                 problem.run_timestep0();
                 ASSERT_EQ(problem.tria->n_global_active_cells(), 512u);
                 problem.run_timestep();
                 // 6 x 6 x 8 of the 512 cells are refined into 8 children each.
                 EXPECT_EQ(problem.tria->n_global_active_cells(), 2528u);
               });
}

// -----------------------------------------------------------------------------
// compute_pressure_at_immersed_surface()
// -----------------------------------------------------------------------------

namespace
{
  // Compute only the multiplier part of the pressure, without the interior
  // stress, so that the expected values depend on the multiplier alone.
  const std::pair<std::string, std::string> multiplier_only =
    {"Remove interior stress from pressure", "false"};

  // Set multiplier dof i to 1 + i.
  void
  set_increasing_multiplier(VesselElasticityProblem<3> &problem)
  {
    auto           &lambda = problem.locally_relevant_solution.block(1);
    LA::MPI::Vector owned(lambda.locally_owned_elements(), MPI_COMM_WORLD);
    for (const auto i : owned.locally_owned_elements())
      owned[i] = 1. + i;
    owned.compress(VectorOperation::insert);
    lambda = owned;
  }

  // Set the multiplier to 1 + i, compute the pressure, and compare it with
  // the formulas of doc/concepts/vessel-pressure.md: inclusion k uses the
  // multiplier block b(k) (its own, or its segment's), only the coefficients
  // 3 and 7 count, and
  //   p_k = (lambda_{b(k),3} + lambda_{b(k),7}) / (2 |S_k|),
  //   p_v = sum_{k in v} (lambda_{b(k),3} + lambda_{b(k),7}) / 2 / |Gamma_v|,
  // with |Gamma_v| the sum of |S_k| over the inclusions of v.
  void
  check_pressure_from_multiplier(VesselElasticityProblem<3> &problem)
  {
    set_increasing_multiplier(problem);
    problem.compute_pressure_at_immersed_surface();

    const auto &inclusions = problem.inclusions;
    const auto  n          = inclusions.n_dofs_per_inclusion();
    const auto  selection  = inclusions.get_selected_coefficients();

    std::vector<unsigned int> block_of(inclusions.n_inclusions(),
                                       numbers::invalid_unsigned_int);
    if (inclusions.cluster_with_segments)
      {
        for (unsigned int s = 0; s < inclusions.n_global_segments(); ++s)
          for (const auto k : inclusions.get_inclusions_in_a_segment(s))
            block_of[k] = s;
      }
    else
      for (unsigned int k = 0; k < block_of.size(); ++k)
        block_of[k] = k;

    std::vector<double> by_inclusion(inclusions.n_inclusions(), 0.);
    std::vector<double> force(inclusions.get_n_vessels(), 0.);
    std::vector<double> area(inclusions.get_n_vessels(), 0.);
    for (unsigned int k = 0; k < block_of.size(); ++k)
      {
        ASSERT_NE(block_of[k], numbers::invalid_unsigned_int)
          << "inclusion " << k;
        double normal_force = 0;
        for (unsigned int j = 0; j < n; ++j)
          if (selection[j] == 3 || selection[j] == 7)
            normal_force += (1. + block_of[k] * n + j) / 2.;
        const auto measure = inclusions.get_section_measure(k);
        by_inclusion[k]    = normal_force / measure;
        force[inclusions.get_vesselID(k)] += normal_force;
        area[inclusions.get_vesselID(k)] += measure;
      }

    const auto computed_by_inclusion =
      gather(problem.vessel_pressure_pointwise);
    const auto computed_by_vessel =
      gather(problem.pressure_at_immersed_surface);
    ASSERT_EQ(computed_by_inclusion.size(), by_inclusion.size());
    ASSERT_EQ(computed_by_vessel.size(), force.size());
    for (unsigned int k = 0; k < by_inclusion.size(); ++k)
      EXPECT_NEAR(computed_by_inclusion[k],
                  by_inclusion[k],
                  1e-12 * std::abs(by_inclusion[k]))
        << "inclusion " << k;
    for (unsigned int v = 0; v < force.size(); ++v)
      EXPECT_NEAR(computed_by_vessel[v],
                  force[v] / area[v],
                  1e-12 * std::abs(force[v] / area[v]))
        << "vessel " << v;
  }

  // Pressure of each vessel after one solve of the point-coupled problem
  // with `n_inclusions` inclusions on the cylinder, split into two vessels.
  std::vector<double>
  solved_vessel_pressure(const unsigned int n_inclusions, const bool cluster)
  {
    std::vector<double> pressure;
    with_problem(point_parameters(
                   {{"Inclusions file", inclusions_file(2, n_inclusions)},
                    {"Cluster inclusions with segments",
                     cluster ? "true" : "false"}}),
                 [&](auto &problem) {
                   problem.run_timestep0();
                   problem.run_timestep();
                   pressure = gather(problem.pressure_at_immersed_surface);
                 });
    return pressure;
  }
} // namespace

// Without clustering, inclusion k owns multiplier block k.
TEST(CoupledElasticity, BOTH_PressureFromMultiplierPoint)
{
  with_problem(point_parameters({multiplier_only}), [](auto &problem) {
    problem.run_timestep0();
    ASSERT_EQ(problem.inclusions.n_dofs(), 50u * 2u);
    check_pressure_from_multiplier(problem);
  });
}

// Coefficients other than 3 and 7 do not exert a normal force on the wall,
// so they do not enter the pressure. Here they are the constant mode in x and
// cos(theta) in y.
TEST(CoupledElasticity, BOTH_PressureIgnoresTangentialCoefficientsPoint)
{
  with_problem(point_parameters(
                 {multiplier_only,
                  {"Number of fourier coefficients", "4"},
                  {"Selection of Fourier coefficients", "0, 3, 4, 7"}}),
               [](auto &problem) {
                 problem.run_timestep0();
                 ASSERT_EQ(problem.inclusions.n_dofs(), 50u * 4u);
                 check_pressure_from_multiplier(problem);
               });
}

// Without any of the coefficients 3 and 7 the multiplier exerts no normal
// force, and the pressure is zero.
TEST(CoupledElasticity, BOTH_PressureWithoutNormalCoefficientsIsZeroPoint)
{
  with_problem(
    point_parameters({multiplier_only,
                      {"Number of fourier coefficients", "2"},
                      {"Selection of Fourier coefficients", "0, 4"}}),
    [](auto &problem) {
      problem.run_timestep0();
      set_increasing_multiplier(problem);
      problem.compute_pressure_at_immersed_surface();
      for (const auto p : gather(problem.pressure_at_immersed_surface))
        EXPECT_EQ(p, 0.);
      for (const auto p : gather(problem.vessel_pressure_pointwise))
        EXPECT_EQ(p, 0.);
    });
}

// With "Cluster inclusions with segments" the multiplier is numbered by
// segment: every inclusion of a segment receives the segment's block.
TEST(CoupledElasticity, BOTH_PressureFromMultiplierClusteredPoint)
{
  with_problem(point_parameters({multiplier_only,
                                 {"Cluster inclusions with segments", "true"}}),
               [](auto &problem) {
                 problem.run_timestep0();
                 const auto n_segments = problem.inclusions.n_global_segments();
                 ASSERT_GT(n_segments, 0u);
                 ASSERT_LT(n_segments, 50u);
                 ASSERT_EQ(problem.inclusions.n_dofs(), n_segments * 2u);
                 check_pressure_from_multiplier(problem);
               });
}

// The pressure is a mean normal stress, so it does not depend on how finely
// the vessel is split into inclusions. With segments the constraint of a
// segment only changes by the quadrature of its wall, and the pressure agrees
// closely.
TEST(CoupledElasticity,
     BOTH_PressureIndependentOfInclusionSpacingClusteredPoint)
{
  const auto coarse = solved_vessel_pressure(50, true);
  const auto fine   = solved_vessel_pressure(100, true);
  ASSERT_EQ(coarse.size(), 2u);
  ASSERT_EQ(fine.size(), 2u);
  for (unsigned int v = 0; v < 2; ++v)
    {
      ASSERT_NE(coarse[v], 0.) << "vessel " << v;
      EXPECT_NEAR(fine[v], coarse[v], 1e-2 * std::abs(coarse[v]))
        << "vessel " << v;
    }
}

// Without segments every inclusion adds its own constraint, so more
// inclusions per bulk cell change the discrete problem. The pressure still
// has the same size: the multiplier of each inclusion scales with its wall
// area.
TEST(CoupledElasticity, BOTH_PressureIndependentOfInclusionSpacingPoint)
{
  const auto coarse = solved_vessel_pressure(50, false);
  const auto fine   = solved_vessel_pressure(100, false);
  ASSERT_EQ(coarse.size(), 2u);
  ASSERT_EQ(fine.size(), 2u);
  for (unsigned int v = 0; v < 2; ++v)
    {
      ASSERT_NE(coarse[v], 0.) << "vessel " << v;
      EXPECT_NEAR(fine[v], coarse[v], 0.1 * std::abs(coarse[v]))
        << "vessel " << v;
    }
}

// Tensor-product coupling on four reduced cells, two per vessel, with the
// selected modes 3 and 7. The multiplier components are set to the linear
// functions lambda_3(x) = 1 + x and lambda_7(x) = 2 + 3x. The pressure at
// each support point is k (lambda_3 + lambda_7) with k = 1/2, since the modes
// are cos(theta) e_x and sin(theta) e_y, up to the polygonal approximation of
// the reference circle (k = 0.475 on the 8-sided polygon of Refinement level
// 1), and the pressure of each
// vessel is the mean of k (lambda_3 + lambda_7) over its cells.
TEST(CoupledElasticity, BOTH_PressureFromMultiplierTensorProduct)
{
  const std::vector<double> vertices = {-1., -0.5, 0., 0.5, 1.};
  with_problem(
    parameters(false,
               reduced_grid("four_cells", vertices, {0, 0, 1, 1}),
               "displacement, vessel_id",
               {multiplier_only}),
    [&](auto &problem) {
      problem.run_timestep0();
      ASSERT_EQ(problem.n_vessels(), 2u);

      const auto &reduced_dh =
        problem.tensor_product_coupling->get_dof_handler();
      ASSERT_EQ(reduced_dh.get_fe().n_components(), 2u);

      const auto lambda_3 = [](const double x) { return 1. + x; };
      const auto lambda_7 = [](const double x) { return 2. + 3. * x; };
      {
        auto           &lambda = problem.locally_relevant_solution.block(1);
        LA::MPI::Vector owned(lambda.locally_owned_elements(), MPI_COMM_WORLD);
        VectorTools::interpolate(
          reduced_dh,
          FunctionFromFunctionObjects<3>(
            {[&](const Point<3> &p) { return lambda_3(p[0]); },
             [&](const Point<3> &p) { return lambda_7(p[0]); }}),
          owned);
        lambda = owned;
      }

      problem.compute_pressure_at_immersed_surface();

      // One pressure per support point, i.e., per vertex for linear elements.
      // Compare the sorted values, since the numbering of the support points
      // follows the reduced DoFHandler.
      auto by_point = gather(problem.vessel_pressure_pointwise);
      ASSERT_EQ(by_point.size(), vertices.size());
      std::sort(by_point.begin(), by_point.end());
      const double k = by_point[0] / (lambda_3(-1.) + lambda_7(-1.));
      EXPECT_NEAR(k, 0.5, 3e-2);
      for (unsigned int n = 0; n < vertices.size(); ++n)
        EXPECT_NEAR(by_point[n],
                    k * (lambda_3(vertices[n]) + lambda_7(vertices[n])),
                    1e-12)
          << "support point " << n;

      // The mean of a linear function over a vessel is its value at the
      // middle of the vessel: x = -0.5 for vessel 0 and x = 0.5 for vessel 1.
      const auto by_vessel = gather(problem.pressure_at_immersed_surface);
      ASSERT_EQ(by_vessel.size(), 2u);
      EXPECT_NEAR(by_vessel[0], k * (lambda_3(-0.5) + lambda_7(-0.5)), 1e-12);
      EXPECT_NEAR(by_vessel[1], k * (lambda_3(0.5) + lambda_7(0.5)), 1e-12);
    });
}

namespace
{
  // Solve, then set the multiplier to zero, so that the pressure computed
  // afterwards is the interior stress alone.
  void
  solve_and_zero_multiplier(VesselElasticityProblem<3> &problem)
  {
    problem.run_timestep0();
    problem.run_timestep();
    auto &lambda = problem.locally_relevant_solution.block(1);
    lambda       = 0;
    problem.compute_pressure_at_immersed_surface();
  }

  // Interior stress 2 (lambda + mu) u_n / r of the point inclusions of
  // parameters(): lambda = mu = 1, r = 0.2, and the reference data 0.1 in
  // the coefficients 3 and 7, i.e., the wall displacement 0.1 (cos(theta),
  // sin(theta)) with mean normal value u_n = 0.1.
  constexpr double point_interior_stress = 2. * (1. + 1.) * 0.1 / 0.2;
} // namespace

// The material inside the vessels contributes the normal stress
// 2 (lambda + mu) u_n / r to the multiplier. With the multiplier set to zero,
// the pressure is this stress alone, on every inclusion and every vessel.
TEST(CoupledElasticity, BOTH_PressureRemovesInteriorStressPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    solve_and_zero_multiplier(problem);
    for (const auto p : gather(problem.vessel_pressure_pointwise))
      EXPECT_NEAR(p, point_interior_stress, 1e-12);
    for (const auto p : gather(problem.pressure_at_immersed_surface))
      EXPECT_NEAR(p, point_interior_stress, 1e-12);
  });
}

// With segments the data of a segment is the sum over its inclusions, and
// each inclusion receives the mean. The data are the same on all inclusions,
// so the interior stress is the same as without segments.
TEST(CoupledElasticity, BOTH_PressureRemovesInteriorStressClusteredPoint)
{
  with_problem(point_parameters({{"Cluster inclusions with segments", "true"}}),
               [](auto &problem) {
                 solve_and_zero_multiplier(problem);
                 for (const auto p : gather(problem.vessel_pressure_pointwise))
                   EXPECT_NEAR(p, point_interior_stress, 1e-12);
                 for (const auto p :
                      gather(problem.pressure_at_immersed_surface))
                   EXPECT_NEAR(p, point_interior_stress, 1e-12);
               });
}

// Tensor-product coupling with the data 0.1 for the modes 3 and 7. The data
// follow the point-coupling convention, so they impose the wall displacement
// 0.1 (cos(theta), sin(theta)) with mean normal value u_n = 0.1, and the
// interior stress is the same as with point coupling, the same at every
// support point and on every vessel. The cross section is refined three
// times: on the coarser polygon of the other tests, u_n is 5% smaller.
TEST(CoupledElasticity, BOTH_PressureRemovesInteriorStressTensorProduct)
{
  with_problem(parameters(false,
                          reduced_grid("four_cells",
                                       {-1., -0.5, 0., 0.5, 1.},
                                       {0, 0, 1, 1}),
                          "displacement, vessel_id",
                          {{"Refinement level", "3"}}),
               [](auto &problem) {
                 solve_and_zero_multiplier(problem);
                 const auto by_point =
                   gather(problem.vessel_pressure_pointwise);
                 ASSERT_EQ(by_point.size(), 5u);
                 EXPECT_NEAR(by_point[0],
                             point_interior_stress,
                             1e-2 * point_interior_stress);
                 for (const auto p : by_point)
                   EXPECT_NEAR(p, by_point[0], 1e-8 * by_point[0]);
                 const auto by_vessel =
                   gather(problem.pressure_at_immersed_surface);
                 ASSERT_EQ(by_vessel.size(), 2u);
                 for (const auto p : by_vessel)
                   EXPECT_NEAR(p, by_point[0], 1e-8 * by_point[0]);
               });
}

// -----------------------------------------------------------------------------
// update_vessel_radius_data(new_data, cells_per_vessel)
// -----------------------------------------------------------------------------

// The samples are at cell centres. End inclusions beyond those centres get
// the nearest cell value, and the inclusions between centres get interpolation.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataByCellsPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    const std::vector<double> ends = {0.1, 0.3, 0.5, 0.9};
    ASSERT_NO_THROW(problem.update_vessel_radius_data(ends, {2, 2}));
    for (unsigned int vessel = 0; vessel < 2; ++vessel)
      for (unsigned int k = 0; k < 25; ++k)
        {
          const double expected =
            interpolated_cell_samples({ends[2 * vessel], ends[2 * vessel + 1]},
                                      k / 24.);
          EXPECT_NEAR(problem.inclusions.inclusions_data[25 * vessel + k][3],
                      expected,
                      1e-12)
            << "vessel " << vessel << ", inclusion " << k;
        }
  });
}

// One cell per vessel gives the same value to all inclusions of the vessel,
// the last one included.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataByOneCellPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    ASSERT_NO_THROW(problem.update_vessel_radius_data({0.2, 0.4}, {1, 1}));
    for (unsigned int i = 0; i < 50; ++i)
      EXPECT_DOUBLE_EQ(problem.inclusions.inclusions_data[i][3],
                       i < 25 ? 0.2 : 0.4)
        << "inclusion " << i;
  });
}

// The samples must match the cell counts and the vessels. These checks also
// hold in Release builds, where a mismatch would read outside the data.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataByCellsWrongSizePoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    EXPECT_ANY_THROW(
      problem.update_vessel_radius_data({0.1, 0.2, 0.3}, {2, 2}));
    EXPECT_ANY_THROW(
      problem.update_vessel_radius_data({0.1, 0.2, 0.3, 0.4, 0.5}, {2, 2}));
    EXPECT_ANY_THROW(problem.update_vessel_radius_data({0.1, 0.2}, {2}));
    EXPECT_ANY_THROW(problem.update_vessel_radius_data({0.1, 0.2}, {2, 0}));
  });
}

// Vessel 1 has a single inclusion, which cannot hold a profile: it gets the
// mean of the samples of its cells, whatever their number, and a single sample
// is kept. Vessel 0 is interpolated as usual.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataByCellsSingleInclusionPoint)
{
  with_problem(
    point_parameters(
      {{"Inclusions file", inclusions_file_with_single_inclusion_vessel()}}),
    [](auto &problem) {
      problem.run_timestep0();
      ASSERT_EQ(problem.n_vessels(), 2u);
      const std::vector<double> vessel_0 = {0.1, 0.5, 0.2};
      ASSERT_NO_THROW(
        problem.update_vessel_radius_data({0.1, 0.5, 0.2, 0.2, 0.4, 0.9, 0.3},
                                          {3, 4}));
      for (unsigned int k = 0; k < 49; ++k)
        EXPECT_NEAR(problem.inclusions.inclusions_data[k][3],
                    interpolated_cell_samples(vessel_0, k / 48.),
                    1e-12)
          << "inclusion " << k;
      EXPECT_NEAR(problem.inclusions.inclusions_data[49][3], 0.45, 1e-12);

      ASSERT_NO_THROW(
        problem.update_vessel_radius_data({0.1, 0.5, 0.7}, {2, 1}));
      EXPECT_DOUBLE_EQ(problem.inclusions.inclusions_data[49][3], 0.7);
    });
}

// Vessels with different numbers of cells. Vessel 0 has three samples, so the
// middle sample lies at inclusion 12 and the interpolation has a kink there.
// Vessel 1 has four samples.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataByCellsInterpolatesPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    const std::vector<std::vector<double>> samples = {{0.1, 0.5, 0.2},
                                                      {0.3, 0.6, 0.4, 0.8}};
    std::vector<double>                    new_data;
    for (const auto &s : samples)
      new_data.insert(new_data.end(), s.begin(), s.end());
    ASSERT_NO_THROW(problem.update_vessel_radius_data(new_data, {3, 4}));
    for (unsigned int vessel = 0; vessel < 2; ++vessel)
      for (unsigned int k = 0; k < 25; ++k)
        EXPECT_NEAR(problem.inclusions.inclusions_data[25 * vessel + k][3],
                    interpolated_cell_samples(samples[vessel], k / 24.),
                    1e-12)
          << "vessel " << vessel << ", inclusion " << k;
  });
}

// -----------------------------------------------------------------------------
// split_pressure_over_dofs()
// -----------------------------------------------------------------------------

// Inclusion i has pressure i. Each vessel has 25 inclusions. Cell centres are
// sampled between the first and last inclusion.
TEST(CoupledElasticity, BOTH_SplitPressureOverInclusionsPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    auto &by_inclusion = problem.vessel_pressure_pointwise;
    by_inclusion.reinit(Utilities::MPI::create_evenly_distributed_partitioning(
                          MPI_COMM_WORLD, 50),
                        MPI_COMM_WORLD);
    for (const auto i : by_inclusion.locally_owned_elements())
      by_inclusion[i] = i;
    by_inclusion.compress(VectorOperation::insert);

    const auto split = problem.split_pressure_over_dofs(
      {49, 49}, Vector<double>(problem.vessel_pressure_pointwise));
    ASSERT_EQ(split.size(), 2u);
    for (unsigned int vessel = 0; vessel < 2; ++vessel)
      {
        ASSERT_EQ(split[vessel].size(), 49u);
        for (unsigned int c = 0; c < 49; ++c)
          EXPECT_NEAR(split[vessel][c],
                      25. * vessel + 24. * (c + 0.5) / 49.,
                      1e-12)
            << "vessel " << vessel << ", cell " << c;
      }
  });
}

// The pressure is not linear in the inclusion index, so this checks
// interpolation to cell centres rather than selecting endpoint inclusions.
TEST(CoupledElasticity,
     BOTH_SplitPressureOverInclusionsOneCellPerInclusionPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    set_vessel_pressure_pointwise(problem,
                                  [](unsigned i) { return 1. * i * i; });

    const auto split = problem.split_pressure_over_dofs(
      {25, 25}, Vector<double>(problem.vessel_pressure_pointwise));
    ASSERT_EQ(split.size(), 2u);
    for (unsigned int vessel = 0; vessel < 2; ++vessel)
      {
        ASSERT_EQ(split[vessel].size(), 25u);
        std::vector<double> vessel_pressure(25);
        for (unsigned int k = 0; k < 25; ++k)
          vessel_pressure[k] = std::pow(25. * vessel + k, 2);
        for (unsigned int c = 0; c < 25; ++c)
          {
            EXPECT_NEAR(split[vessel][c],
                        interpolated_sample(vessel_pressure, (c + 0.5) / 25.),
                        1e-12)
              << "vessel " << vessel << ", cell " << c;
          }
      }
  });
}

// One cell per vessel gets the mean pressure of the inclusions of that
// vessel: 12 for inclusions 0-24 and 37 for inclusions 25-49.
TEST(CoupledElasticity, BOTH_SplitPressureOverInclusionsOneCellPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    set_vessel_pressure_pointwise(problem, [](unsigned i) { return 1. * i; });

    const auto split = problem.split_pressure_over_dofs(
      {1, 1}, Vector<double>(problem.vessel_pressure_pointwise));
    ASSERT_EQ(split.size(), 2u);
    ASSERT_EQ(split[0].size(), 1u);
    ASSERT_EQ(split[1].size(), 1u);
    EXPECT_NEAR(split[0][0], 12., 1e-12);
    EXPECT_NEAR(split[1][0], 37., 1e-12);
  });
}

// Vessels with different numbers of cells and a pressure that is not linear
// in the inclusion index: each cell receives the pressure at its centre.
TEST(CoupledElasticity, BOTH_SplitPressureOverInclusionsInterpolatesPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    const auto pressure = [](unsigned i) { return 1. * i * i; };
    set_vessel_pressure_pointwise(problem, pressure);

    const std::vector<int> n_cells = {3, 7};
    const auto             split   = problem.split_pressure_over_dofs(
      n_cells, Vector<double>(problem.vessel_pressure_pointwise));
    ASSERT_EQ(split.size(), 2u);
    for (unsigned int vessel = 0; vessel < 2; ++vessel)
      {
        std::vector<double> vessel_pressure(25);
        for (unsigned int k = 0; k < 25; ++k)
          vessel_pressure[k] = pressure(25 * vessel + k);

        ASSERT_EQ(split[vessel].size(), static_cast<unsigned>(n_cells[vessel]));
        for (int c = 0; c < n_cells[vessel]; ++c)
          EXPECT_NEAR(split[vessel][c],
                      interpolated_sample(vessel_pressure,
                                          (static_cast<double>(c) + 0.5) /
                                            n_cells[vessel]),
                      1e-12)
            << "vessel " << vessel << ", cell " << c;
      }
  });
}

// Vessel 1 has a single inclusion, so all its cells get the pressure of that
// inclusion, whatever the number of cells. Vessel 0 is split as usual.
TEST(CoupledElasticity, BOTH_SplitPressureOverInclusionsSingleInclusionPoint)
{
  with_problem(point_parameters(
                 {{"Inclusions file",
                   inclusions_file_with_single_inclusion_vessel()}}),
               [](auto &problem) {
                 problem.run_timestep0();
                 ASSERT_EQ(problem.n_vessels(), 2u);
                 const auto pressure = [](unsigned i) { return 1. * i * i; };
                 set_vessel_pressure_pointwise(problem, pressure);

                 std::vector<double> vessel_pressure(49);
                 for (unsigned int k = 0; k < 49; ++k)
                   vessel_pressure[k] = pressure(k);

                 const auto split = problem.split_pressure_over_dofs(
                   {3, 4}, Vector<double>(problem.vessel_pressure_pointwise));
                 ASSERT_EQ(split.size(), 2u);
                 ASSERT_EQ(split[0].size(), 3u);
                 for (unsigned int c = 0; c < 3; ++c)
                   EXPECT_NEAR(split[0][c],
                               interpolated_sample(
                                 vessel_pressure, (c + 0.5) / 3.),
                               1e-12)
                     << "cell " << c;
                 ASSERT_EQ(split[1].size(), 4u);
                 for (unsigned int c = 0; c < 4; ++c)
                   EXPECT_DOUBLE_EQ(split[1][c], pressure(49)) << "cell " << c;

                 // One cell in each vessel: the mean pressure of vessel 0, and
                 // the pressure of the only inclusion of vessel 1.
                 const auto one_cell = problem.split_pressure_over_dofs(
                   {1, 1}, Vector<double>(problem.vessel_pressure_pointwise));
                 ASSERT_EQ(one_cell.size(), 2u);
                 ASSERT_EQ(one_cell[0].size(), 1u);
                 ASSERT_EQ(one_cell[1].size(), 1u);
                 double mean = 0;
                 for (const auto p : vessel_pressure)
                   mean += p;
                 mean /= vessel_pressure.size();
                 EXPECT_NEAR(one_cell[0][0], mean, 1e-10);
                 EXPECT_DOUBLE_EQ(one_cell[1][0], pressure(49));
               });
}

// The number of cells must be given for each vessel.
TEST(CoupledElasticity,
     BOTH_SplitPressureOverInclusionsWrongNumberOfVesselsPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    set_vessel_pressure_pointwise(problem, [](unsigned i) { return 1. * i; });
    EXPECT_ANY_THROW(problem.split_pressure_over_dofs(
      {49}, Vector<double>(problem.vessel_pressure_pointwise)));
  });
}

// A vessel without cells is rejected.
TEST(CoupledElasticity, BOTH_SplitPressureOverInclusionsZeroCellsPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    set_vessel_pressure_pointwise(problem, [](unsigned i) { return 1. * i; });
    EXPECT_ANY_THROW(problem.split_pressure_over_dofs(
      {49, 0}, Vector<double>(problem.vessel_pressure_pointwise)));
  });
}


TEST(CoupledElasticity, BOTH_PressureZeroExtendsMissingWallSamples)
{
  for (const bool point_coupling : {true, false})
    for (const unsigned int datum : {0u, 1u, 2u})
      for (const double center_y : {0., .95, 1.05, 2.})
        {
          const bool interior_only = datum != 0;
          const bool rigid_only    = datum == 2;
          SCOPED_TRACE(point_coupling);
          SCOPED_TRACE(datum);
          SCOPED_TRACE(center_y);
          std::ostringstream grid;
          grid
            << "# vtk DataFile Version 3.0\nline\nASCII\nDATASET UNSTRUCTURED_GRID\n"
            << "POINTS 2 double\n-.5 " << center_y << " 0\n.5 " << center_y
            << " 0\nCELLS 1 3\n2 0 1\nCELL_TYPES 1\n3\nCELL_DATA 1\n"
            << "SCALARS vessel_id int\nLOOKUP_TABLE default\n0\n";
          const auto line = input_file("pressure_overlap.vtk", grid.str());
          std::ostringstream inclusion;
          inclusion << "0 " << center_y << " 0 1 0 0 .2 0\n";
          const auto inclusion_file =
            input_file("pressure_overlap.txt", inclusion.str());
          const Overrides overrides = {
            {"Remove interior stress from pressure",
             interior_only ? "true" : "false"},
            {"Inclusions file", inclusion_file},
            {"Cluster inclusions with segments", "false"},
            {"Number of fourier coefficients", "3"},
            {"Selection of Fourier coefficients", "1,3,7"},
            {"Reference inclusion data",
             rigid_only ? "0,1,0,0,0,0,0,0,0" : "0,0,0,.1,0,0,0,.1,0"},
            {"Selected modes", "1,3,7"},
            {"Reduced right hand side", rigid_only ? "1;0;0" : "0;.1;.1"}};
          with_problem(
            parameters(point_coupling, line, "vessel_id", overrides),
            [&](auto &problem) {
              problem.run_timestep0();
              auto &lambda = problem.locally_relevant_solution.block(1);
              LA::MPI::Vector owned(lambda.locally_owned_elements(),
                                    MPI_COMM_WORLD);
              if (point_coupling)
                {
                  for (const auto i : owned.locally_owned_elements())
                    owned[i] = interior_only ?
                                 0. :
                                 (i % 3 == 0 ? 1. : (i % 3 == 2 ? .25 : 0.));
                }
              else
                VectorTools::interpolate(
                  problem.tensor_product_coupling->get_dof_handler(),
                  Functions::ConstantFunction<3>(std::vector<double>{
                    interior_only ? 0. : 1., 0., interior_only ? 0. : .25}),
                  owned);
              owned.compress(VectorOperation::insert);
              lambda = owned;
              problem.compute_pressure_at_immersed_surface();
              double     local_force = 0., local_area = 0.;
              const auto located = [](const Point<3> &p) {
                return p[0] >= -1. && p[0] <= 1. && p[1] >= -1. && p[1] <= 1. &&
                       p[2] >= -1. && p[2] <= 1.;
              };
              if (point_coupling)
                {
                  const auto source =
                    Utilities::MPI::create_evenly_distributed_partitioning(
                      MPI_COMM_WORLD, 1);
                  for (const auto i : source)
                    {
                      const auto points =
                        problem.inclusions.get_current_support_points(i);
                      const auto measure =
                        problem.inclusions.get_section_measure(i);
                      for (unsigned int q = 0; q < points.size(); ++q)
                        {
                          const auto weight = measure / points.size();
                          local_area += weight;
                          if (located(points[q]))
                            local_force +=
                              weight *
                              (interior_only ?
                                 (rigid_only ? 0. : 2.) :
                                 ((points[q][1] - center_y) / .2 +
                                  .25 * std::pow((points[q][1] - center_y) / .2,
                                                 2)) /
                                   measure);
                        }
                    }
                }
              else
                {
                  const auto &coupling = *problem.tensor_product_coupling;
                  const auto &points   = coupling.get_locally_owned_qpoints();
                  const auto &centers =
                    coupling.get_locally_owned_reduced_qpoints();
                  const auto &weights   = coupling.get_locally_owned_weights();
                  const auto  n_section = coupling.get_reference_cross_section()
                                           .get_global_quadrature()
                                           .size();
                  ASSERT_EQ(points.size(), centers.size() * n_section);
                  double weighted_radius = 0., nominal_area = 0.;
                  for (unsigned int q = 0; q < points.size(); ++q)
                    {
                      weighted_radius +=
                        weights[q][0] *
                        (points[q] - centers[q / n_section]).norm();
                      nominal_area += weights[q][0];
                    }
                  const double interior_stress =
                    rigid_only ?
                      0. :
                      10. *
                        Utilities::MPI::sum(weighted_radius, MPI_COMM_WORLD) /
                        Utilities::MPI::sum(nominal_area, MPI_COMM_WORLD);
                  for (unsigned int q = 0; q < points.size(); ++q)
                    {
                      const auto radial = points[q] - centers[q / n_section];
                      const auto radius = radial.norm();
                      local_area += weights[q][0];
                      if (located(points[q]))
                        local_force +=
                          weights[q][0] *
                          (interior_only ?
                             interior_stress :
                             (radial[1] / radius +
                              .25 * radial[1] * radial[1] / (.2 * radius)));
                    }
                }
              const auto force =
                Utilities::MPI::sum(local_force, MPI_COMM_WORLD);
              const auto area = Utilities::MPI::sum(local_area, MPI_COMM_WORLD);
              const auto expected = force / area;
              if (center_y == .95 && !interior_only)
                {
                  EXPECT_LT(expected, -.01);
                }
              if (center_y == 2.)
                {
                  EXPECT_DOUBLE_EQ(expected, 0.);
                }
              for (const auto pressure :
                   gather(problem.pressure_at_immersed_surface))
                EXPECT_NEAR(pressure, expected, 1.e-11);
              for (const auto pressure :
                   gather(problem.vessel_pressure_pointwise))
                EXPECT_NEAR(pressure, expected, 1.e-11);
            });
        }
}


TEST(CoupledElasticity,
     BOTH_TensorPressurePreservesCenterlineMeanWithVariableRadius)
{
  for (const double center_y : {0., .95})
    {
      SCOPED_TRACE(center_y);
      std::ostringstream grid;
      grid
        << "# vtk DataFile Version 3.0\nline\nASCII\nDATASET UNSTRUCTURED_GRID\n"
        << "POINTS 2 double\n0 " << center_y << " 0\n1 " << center_y
        << " 0\nCELLS 1 3\n2 0 1\nCELL_TYPES 1\n3\nCELL_DATA 1\n"
        << "SCALARS vessel_id int\nLOOKUP_TABLE default\n0\n";
      const auto line = input_file("variable_radius_pressure.vtk", grid.str());
      with_problem(
        parameters(false,
                   line,
                   "vessel_id",
                   {multiplier_only, {"Thickness", ".1*(1+x)"}}),
        [&](auto &problem) {
          problem.run_timestep0();
          const auto &coupling = *problem.tensor_product_coupling;
          const auto &section  = coupling.get_reference_cross_section();
          const auto &section_quadrature = section.get_global_quadrature();
          double      moment             = 0.;
          for (unsigned int q = 0; q < section_quadrature.size(); ++q)
            {
              const auto xi = section_quadrature.point(q);
              moment +=
                xi[0] * xi[0] / xi.norm() * section_quadrature.weight(q);
            }
          moment /= section.measure();
          ASSERT_GT(moment, 0.);
          auto           &lambda = problem.locally_relevant_solution.block(1);
          LA::MPI::Vector owned(lambda.locally_owned_elements(),
                                MPI_COMM_WORLD);
          VectorTools::interpolate(
            coupling.get_dof_handler(),
            FunctionFromFunctionObjects<3>(
              {[moment](const Point<3> &p) { return p[0] / (2. * moment); },
               [moment](const Point<3> &p) { return p[0] / (2. * moment); }}),
            owned);
          lambda = owned;
          problem.compute_pressure_at_immersed_surface();

          const auto &points  = coupling.get_locally_owned_qpoints();
          const auto &centers = coupling.get_locally_owned_reduced_qpoints();
          const auto &weights = coupling.get_locally_owned_weights();
          const auto &representative_weights =
            coupling.get_locally_owned_reduced_weights();
          std::vector<double> denominator(centers.size(), 0.),
            numerator(centers.size(), 0.);
          for (unsigned int q = 0; q < points.size(); ++q)
            {
              const auto rep    = q / section_quadrature.size();
              const auto x      = centers[rep][0];
              const auto radius = (points[q] - centers[rep]).norm();
              denominator[rep] += weights[q][0];
              if (points[q][0] >= -1. && points[q][0] <= 1. &&
                  points[q][1] >= -1. && points[q][1] <= 1. &&
                  points[q][2] >= -1. && points[q][2] <= 1.)
                numerator[rep] +=
                  weights[q][0] * x / (2. * moment) * radius / (.1 * (1. + x));
            }
          double b0 = 0., b1 = 0.;
          for (unsigned int q = 0; q < centers.size(); ++q)
            {
              const auto mean   = numerator[q] / denominator[q];
              const auto weight = representative_weights[q][0];
              b0 += weight * mean * (1. - centers[q][0]);
              b1 += weight * mean * centers[q][0];
            }
          b0                  = Utilities::MPI::sum(b0, MPI_COMM_WORLD);
          b1                  = Utilities::MPI::sum(b1, MPI_COMM_WORLD);
          const auto pressure = gather(problem.pressure_at_immersed_surface);
          ASSERT_EQ(pressure.size(), 1u);
          EXPECT_NEAR(pressure[0], b0 + b1, 1.e-11);
          if (center_y == 0.)
            {
              // p(s)=s and r(s)=.1*(1+s): centerline mean 1/2, wall mean 5/9.
              EXPECT_NEAR(pressure[0], .5, 1.e-12);
            }
          // On [0,1], the exact scalar mass inverse is [[4,-2],[-2,4]].
          std::vector<double> expected = {4. * b0 - 2. * b1,
                                          -2. * b0 + 4. * b1};
          auto coefficients = gather(problem.vessel_pressure_pointwise);
          std::sort(expected.begin(), expected.end());
          std::sort(coefficients.begin(), coefficients.end());
          ASSERT_EQ(coefficients.size(), expected.size());
          for (unsigned int i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(coefficients[i], expected[i], 1.e-11);
        });
    }
}


TEST(CoupledElasticity,
     BOTH_TensorInteriorPreservesNominalProjectionAndCellMaterialMean)
{
  for (const bool correlated_material : {true, false})
    {
      SCOPED_TRACE(correlated_material);
      const auto line =
        reduced_grid("interior_nominal_projection", {0., 1.}, {0});
      auto text = parameters(false,
                             line,
                             "vessel_id",
                             {{"Remove interior stress from pressure", "true"},
                              {"Thickness", ".1*(1+x)"},
                              {"Reduced right hand side",
                               correlated_material ? "1;1" : "x*x;x*x"}});
      text += R"(
subsection Immersed Problem
  subsection Material properties
    subsection low
      set Density = 0
      set Lame lambda = .5
      set Lame mu = .5
    end
    subsection high
      set Density = 0
      set Lame lambda = 1
      set Lame mu = 1
    end
  end
end
)";
      ParameterAcceptor::clear();
      ElasticityProblemParameters<3> par;
      par.material_properties_by_id[7] =
        std::make_unique<MaterialProperties>("low");
      par.material_properties_by_id[8] =
        std::make_unique<MaterialProperties>("high");
      VesselElasticityProblem<3> problem(par);
      initialize_parameters();
      ParameterAcceptor::prm.parse_input_from_string(text);
      ParameterAcceptor::parse_all_parameters();
      problem.run_timestep0();
      for (const auto &cell : problem.dh.active_cell_iterators())
        if (cell->is_locally_owned())
          cell->set_material_id(
            correlated_material && cell->center()[0] < .5 ? 7 : 8);
      auto &lambda = problem.locally_relevant_solution.block(1);
      lambda       = 0.;
      problem.compute_pressure_at_immersed_surface();
      for (const auto i : lambda.locally_owned_elements())
        EXPECT_DOUBLE_EQ(lambda[i], 0.);
      const auto &coupling   = *problem.tensor_product_coupling;
      const auto &section    = coupling.get_reference_cross_section();
      const auto &quadrature = section.get_global_quadrature();
      double      moment     = 0.;
      for (unsigned int q = 0; q < quadrature.size(); ++q)
        {
          const auto xi = quadrature.point(q);
          moment += xi[0] * xi[0] / xi.norm() * quadrature.weight(q);
        }
      moment /= section.measure();
      const auto &points   = coupling.get_locally_owned_reduced_qpoints();
      const auto &weights  = coupling.get_locally_owned_reduced_weights();
      double      integral = 0., b0 = 0., b1 = 0.;
      for (unsigned int q = 0; q < points.size(); ++q)
        {
          const double x = points[q][0];
          // Projection of x^2 into P1 with weight (1+x): endpoints -5/26,
          // 111/130.
          const double datum =
            correlated_material ? 1. : -5. / 26. + (68. / 65.) * x;
          // Equal numbers of samples see K=2 and K=4 in the correlated case.
          const double stiffness = correlated_material ? 3. : 4.;
          const double pressure =
            stiffness * 2. * moment * datum / (.1 * (1. + x));
          integral += weights[q][0] * pressure;
          b0 += weights[q][0] * pressure * (1. - x);
          b1 += weights[q][0] * pressure * x;
        }
      integral            = Utilities::MPI::sum(integral, MPI_COMM_WORLD);
      b0                  = Utilities::MPI::sum(b0, MPI_COMM_WORLD);
      b1                  = Utilities::MPI::sum(b1, MPI_COMM_WORLD);
      const auto pressure = gather(problem.pressure_at_immersed_surface);
      ASSERT_EQ(pressure.size(), 1u);
      EXPECT_NEAR(pressure[0], integral, 1.e-10);
      auto coefficients            = gather(problem.vessel_pressure_pointwise);
      std::vector<double> expected = {4. * b0 - 2. * b1, -2. * b0 + 4. * b1};
      std::sort(coefficients.begin(), coefficients.end());
      std::sort(expected.begin(), expected.end());
      ASSERT_EQ(coefficients.size(), expected.size());
      for (unsigned int i = 0; i < expected.size(); ++i)
        EXPECT_NEAR(coefficients[i], expected[i], 1.e-10);
    }
}

namespace
{
  // Cells [-0.9,-0.3], [-0.3,0.3], [0.3,0.9] with the given vessel ids.
  std::string
  three_cell_grid(const std::vector<unsigned int> &vessel_ids)
  {
    std::string name = "three_cells";
    for (const auto id : vessel_ids)
      name += "_" + std::to_string(id);
    return reduced_grid(name, {-0.9, -0.3, 0.3, 0.9}, vessel_ids);
  }

  // The steps of run_timestep0() for tensor-product coupling, without
  // make_vessel_index_of_a_cell(): the coupling object only exists after
  // setup_dofs().
  void
  setup_tensor_product(VesselElasticityProblem<3> &problem)
  {
    problem.make_grid();
    problem.setup_fe();
    problem.setup_dofs();
  }

  // Reduced grid of three_cell_grid() with vessel ids 0, 0, 1.
  std::string
  tensor_parameters(const std::string &fields    = "displacement, vessel_id",
                    const Overrides   &overrides = {})
  {
    return parameters(false, three_cell_grid({0, 0, 1}), fields, overrides);
  }

  // Serial runs write the pressure as text, parallel runs as HDF5.
  std::string
  pressure_file(const VesselElasticityProblem<3> &problem)
  {
    const bool serial = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) == 1;
    return problem.par.output_directory + "/" + problem.par.output_name +
           (serial ? "_externalPressure.txt" : "_externalPressure.h5");
  }

  // Lines of the serial pressure file that start with `prefix`.
  unsigned int
  count_lines_starting_with(const std::string &filename,
                            const std::string &prefix)
  {
    std::ifstream file(filename);
    std::string   line;
    unsigned int  n = 0;
    while (std::getline(file, line))
      if (line.rfind(prefix, 0) == 0)
        ++n;
    return n;
  }
} // namespace

// -----------------------------------------------------------------------------
// run_timestep0() and run_timestep() with tensor-product coupling
// -----------------------------------------------------------------------------

// The tensor-product coupling is created, the multiplier block is indexed by
// the reduced dofs, and every reduced cell has an entry in the vessel index.
TEST(CoupledElasticity, BOTH_RunTimestep0TensorProduct)
{
  with_problem(tensor_parameters(), [](auto &problem) {
    ASSERT_NO_THROW(problem.run_timestep0());
    ASSERT_TRUE(problem.tensor_product_coupling);
    const auto &reduced_dh = problem.tensor_product_coupling->get_dof_handler();
    EXPECT_EQ(problem.locally_relevant_solution.block(1).size(),
              reduced_dh.n_dofs());
    EXPECT_EQ(problem.get_vessel_index_of_a_cell().size(),
              reduced_dh.get_triangulation().n_active_cells());
  });
}

// The pressure file is created at cycle 0 and appended to at later cycles.
TEST(CoupledElasticity, BOTH_RunTimestepOutputsPressureTensorProduct)
{
  with_problem(tensor_parameters("displacement, vessel_id",
                                 {{"Output name", "output_pressure_tensor"}}),
               [](auto &problem) {
                 const auto filename = pressure_file(problem);
                 std::filesystem::remove(filename);
                 setup_tensor_product(problem);
                 problem.make_vessel_index_of_a_cell();
                 ASSERT_NO_THROW(problem.run_timestep());
                 ASSERT_NO_THROW(problem.run_timestep());
                 ASSERT_TRUE(std::filesystem::exists(filename)) << filename;
                 if (Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) == 1)
                   {
                     EXPECT_EQ(count_lines_starting_with(
                                 filename, "cycle vessel0 vessel1 "),
                               1u);
                     EXPECT_EQ(count_lines_starting_with(filename, "0 "), 1u);
                     EXPECT_EQ(count_lines_starting_with(filename, "1 "), 1u);
                   }
               });
}

// From cycle 1 on, run_timestep() reassembles the coupling and solves again
// without the refinement cycles of cycle 0. With unchanged data it must give
// the same pressure as cycle 0.
TEST(CoupledElasticity, BOTH_RunTimestepReassemblesCouplingRhsTensorProduct)
{
  with_problem(tensor_parameters(), [](auto &problem) {
    setup_tensor_product(problem);
    problem.make_vessel_index_of_a_cell();
    ASSERT_NO_THROW(problem.run_timestep());
    const auto first = gather(problem.pressure_at_immersed_surface);
    ASSERT_NO_THROW(problem.run_timestep());
    const auto second = gather(problem.pressure_at_immersed_surface);

    ASSERT_EQ(first.size(), 2u);
    ASSERT_EQ(second.size(), 2u);
    for (unsigned int v = 0; v < 2; ++v)
      {
        ASSERT_NE(first[v], 0.0);
        EXPECT_NEAR(second[v], first[v], 1e-6 * std::abs(first[v]))
          << "vessel " << v;
      }
  });
}


// -----------------------------------------------------------------------------
// update_vessel_radius_data() and split_pressure_over_dofs() with
// tensor-product coupling
// -----------------------------------------------------------------------------

namespace
{
  // Reduced grid from x = -1 to x = 1 with two cells per vessel: vessel 0
  // covers x in [-1, 0] and vessel 1 x in [0, 1]. Both start at their
  // smallest x, which lies in their first cell of the file.
  std::string
  two_vessel_tensor_parameters(const Overrides &overrides = {})
  {
    return parameters(false,
                      reduced_grid("two_vessels",
                                   {-1., -0.5, 0., 0.5, 1.},
                                   {0, 0, 1, 1}),
                      "displacement, vessel_id",
                      overrides);
  }

  // Check that every locally owned reduced quadrature point has the radial
  // data value(vessel, x) in both selected modes 3 and 7.
  void
  check_tensor_wall_data(
    const VesselElasticityProblem<3>                            &problem,
    const std::function<double(unsigned int, const Point<3> &)> &value)
  {
    const auto    &coupling   = *problem.tensor_product_coupling;
    const auto    &reduced_dh = coupling.get_dof_handler();
    const auto     data       = coupling.source_modal_data_values();
    FEValues<1, 3> values(reduced_dh.get_fe(),
                          coupling.get_quadrature(),
                          update_quadrature_points);
    unsigned int   n_checked = 0;
    for (const auto &cell : reduced_dh.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          values.reinit(cell);
          const auto vessel =
            problem.get_vessel_index_of_a_cell()[cell->active_cell_index()];
          const auto &cell_data = data.at(cell->global_active_cell_index());
          for (unsigned int q = 0; q < cell_data.size(); ++q)
            {
              ASSERT_EQ(cell_data[q].size(), 2u);
              const double expected = value(vessel, values.quadrature_point(q));
              for (const double coefficient : cell_data[q])
                EXPECT_NEAR(coefficient, expected, 1e-12)
                  << "vessel " << vessel << ", x "
                  << values.quadrature_point(q)[0];
              ++n_checked;
            }
        }
    EXPECT_GT(Utilities::MPI::sum(n_checked, MPI_COMM_WORLD), 0u);
  }
} // namespace

// One value per vessel replaces the Reduced right hand side expression in the
// radial modes 3 and 7.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataPerVesselTensorProduct)
{
  with_problem(two_vessel_tensor_parameters(), [](auto &problem) {
    problem.run_timestep0();
    check_tensor_wall_data(problem,
                           [](unsigned int, const Point<3> &) { return 0.1; });
    ASSERT_NO_THROW(problem.update_vessel_radius_data({0.3, 0.7}));
    check_tensor_wall_data(problem, [](unsigned int vessel, const Point<3> &) {
      return vessel == 0 ? 0.3 : 0.7;
    });
  });
}

// Samples per vessel are equally spaced at the cell centres and interpolated
// linearly: 0, 1, 2 on vessel 0 at x = -5/6, -1/2, -1/6 and 5, 7 on vessel 1
// at x = 1/4, 3/4. The ends are extended constantly.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataByCellsTensorProduct)
{
  with_problem(two_vessel_tensor_parameters(), [](auto &problem) {
    problem.run_timestep0();
    ASSERT_NO_THROW(
      problem.update_vessel_radius_data({0., 1., 2., 5., 7.}, {3, 2}));
    check_tensor_wall_data(problem, [](unsigned int vessel, const Point<3> &p) {
      if (vessel == 0)
        {
          if (p[0] <= -5. / 6.)
            return 0.;
          if (p[0] <= -0.5)
            return 3. * (p[0] + 5. / 6.);
          if (p[0] <= -1. / 6.)
            return 1. + 3. * (p[0] + 0.5);
          return 2.;
        }
      if (p[0] <= 0.25)
        return 5.;
      if (p[0] <= 0.75)
        return 5. + 4. * (p[0] - 0.25);
      return 7.;
    });
  });
}

// The data need one value per vessel, or samples matching the cell counts.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataWrongSizeTensorProduct)
{
  with_problem(two_vessel_tensor_parameters(), [](auto &problem) {
    problem.run_timestep0();
    EXPECT_ANY_THROW(problem.update_vessel_radius_data({0.1, 0.2, 0.3}));
    EXPECT_ANY_THROW(problem.update_vessel_radius_data({0.1, 0.2, 0.3}, {2}));
    EXPECT_ANY_THROW(
      problem.update_vessel_radius_data({0.1, 0.2, 0.3}, {2, 2}));
    EXPECT_ANY_THROW(problem.update_vessel_radius_data({0.1, 0.2}, {2, 0}));
  });
}

// The updated data reach the solve with the meaning of the Reduced right hand
// side 0.1; 0.1: doubling the radial displacement doubles the pressure.
TEST(CoupledElasticity, BOTH_UpdateVesselRadiusDataChangesPressureTensorProduct)
{
  with_problem(two_vessel_tensor_parameters(), [](auto &problem) {
    problem.run_timestep0();
    problem.run_timestep();
    const auto before = gather(problem.pressure_at_immersed_surface);

    ASSERT_NO_THROW(problem.update_vessel_radius_data({0.2, 0.2}));
    problem.run_timestep();
    const auto after = gather(problem.pressure_at_immersed_surface);

    ASSERT_EQ(before.size(), 2u);
    ASSERT_EQ(after.size(), 2u);
    for (unsigned int v = 0; v < 2; ++v)
      {
        ASSERT_NE(before[v], 0.0) << "vessel " << v;
        EXPECT_NEAR(after[v], 2 * before[v], 1e-6 * std::abs(before[v]))
          << "vessel " << v;
      }
  });
}

// Refinement around inclusions only exists for point coupling, so the mesh is
// left unchanged.
TEST(CoupledElasticity, BOTH_RunTimestepInclusionsStrategyTensorProduct)
{
  with_problem(tensor_parameters("displacement, vessel_id",
                                 {{"Strategy", "inclusions"}}),
               [](auto &problem) {
                 setup_tensor_product(problem);
                 problem.make_vessel_index_of_a_cell();
                 const auto n_cells = problem.tria->n_global_active_cells();
                 ASSERT_NO_THROW(problem.run_timestep());
                 EXPECT_EQ(problem.tria->n_global_active_cells(), n_cells);
               });
}

// -----------------------------------------------------------------------------
// make_vessel_index_of_a_cell(), get_vessel_index_of_a_cell(), n_vessels()
// -----------------------------------------------------------------------------

// "vessel_id" is not listed in the input file fields, and the error says so.
TEST(CoupledElasticity, BOTH_MakeVesselIndexOfACellRequiresVesselIdField)
{
  with_problem(parameters(false, three_cell_grid({0, 0, 1}), "displacement"),
               [](auto &problem) {
                 setup_tensor_product(problem);
                 try
                   {
                     problem.make_vessel_index_of_a_cell();
                     FAIL() << "make_vessel_index_of_a_cell() did not throw";
                   }
                 catch (const ExceptionBase &exc)
                   {
                     EXPECT_NE(std::string(exc.what()).find("vessel_id"),
                               std::string::npos);
                   }
               });
}

// Cells have vessel ids 0, 0, 1, so vessel 1 holds one third of the cells,
// also after uniform refinement of the reduced grid.
TEST(CoupledElasticity, BOTH_VesselIndexOfACellTwoVessels)
{
  with_problem(parameters(false,
                          three_cell_grid({0, 0, 1}),
                          "displacement, vessel_id"),
               [](auto &problem) {
                 setup_tensor_product(problem);
                 problem.make_vessel_index_of_a_cell();
                 ASSERT_EQ(problem.n_vessels(), 2u);

                 std::vector<unsigned int> local_count(2, 0);
                 for (const auto id : problem.get_vessel_index_of_a_cell())
                   if (id != numbers::invalid_unsigned_int)
                     {
                       ASSERT_LT(id, 2u);
                       ++local_count[id];
                     }
                 std::vector<unsigned int> n_cells(2, 0);
                 Utilities::MPI::sum(local_count, MPI_COMM_WORLD, n_cells);
                 ASSERT_GT(n_cells[1], 0u);
                 EXPECT_EQ(n_cells[0], 2 * n_cells[1]);
               });
}

// Cells have vessel ids 0, 0, 2: id 1 is missing.
TEST(CoupledElasticity, BOTH_VesselIndexOfACellRejectsGap)
{
  with_problem(parameters(false,
                          three_cell_grid({0, 0, 2}),
                          "displacement, vessel_id"),
               [](auto &problem) {
                 setup_tensor_product(problem);
                 EXPECT_ANY_THROW(problem.make_vessel_index_of_a_cell());
               });
}



// The pointwise pressures at the reduced support points are interpolated in
// arc length to equally spaced samples of each vessel. With a multiplier
// linear in x, the pressure is k (lambda_3 + lambda_7)(x) at every support
// point (see BOTH_PressureFromMultiplierTensorProduct), and so at every
// sample; a single sample receives the vessel mean.
TEST(CoupledElasticity, BOTH_SplitPressureOverInclusionsTensorProduct)
{
  with_problem(
    two_vessel_tensor_parameters({multiplier_only}), [](auto &problem) {
      problem.run_timestep0();
      const auto &reduced_dh =
        problem.tensor_product_coupling->get_dof_handler();
      const auto lambda_3 = [](const double x) { return 1. + x; };
      const auto lambda_7 = [](const double x) { return 2. + 3. * x; };
      {
        auto           &lambda = problem.locally_relevant_solution.block(1);
        LA::MPI::Vector owned(lambda.locally_owned_elements(), MPI_COMM_WORLD);
        VectorTools::interpolate(
          reduced_dh,
          FunctionFromFunctionObjects<3>(
            {[&](const Point<3> &p) { return lambda_3(p[0]); },
             [&](const Point<3> &p) { return lambda_7(p[0]); }}),
          owned);
        lambda = owned;
      }
      problem.compute_pressure_at_immersed_surface();

      const Vector<double> pressure(problem.vessel_pressure_pointwise);
      auto                 sorted = gather(problem.vessel_pressure_pointwise);
      std::sort(sorted.begin(), sorted.end());
      const double k        = sorted[0] / (lambda_3(-1.) + lambda_7(-1.));
      const auto   expected = [&](const double x) {
        return k * (lambda_3(x) + lambda_7(x));
      };

      const auto split = problem.split_pressure_over_dofs({3, 2}, pressure);
      ASSERT_EQ(split.size(), 2u);
      ASSERT_EQ(split[0].size(), 3u);
      ASSERT_EQ(split[1].size(), 2u);
      for (unsigned int j = 0; j < 3; ++j)
        EXPECT_NEAR(split[0][j], expected(-1. + (j + 0.5) / 3.), 1e-12)
          << "vessel 0, sample " << j;
      for (unsigned int j = 0; j < 2; ++j)
        EXPECT_NEAR(split[1][j], expected((j + 0.5) / 2.), 1e-12)
          << "vessel 1, sample " << j;

      const auto means     = problem.split_pressure_over_dofs({1, 1}, pressure);
      const auto by_vessel = gather(problem.pressure_at_immersed_surface);
      ASSERT_EQ(means.size(), 2u);
      for (unsigned int v = 0; v < 2; ++v)
        {
          ASSERT_EQ(means[v].size(), 1u);
          EXPECT_NEAR(means[v][0], by_vessel[v], 1e-12) << "vessel " << v;
        }

      EXPECT_ANY_THROW(problem.split_pressure_over_dofs({3}, pressure));
      EXPECT_ANY_THROW(problem.split_pressure_over_dofs({3, 0}, pressure));
    });
}


// -----------------------------------------------------------------------------
// Exchange with the 1D model, back and forth, without running either model
// -----------------------------------------------------------------------------

// The 1D model sends wall displacement samples, one per cell; the 3D problem
// takes them over, and the same quantity is returned as a pressure at the same
// cell centres. The samples must come back unchanged.
TEST(CoupledElasticity, BOTH_ExchangeWithFlowModelRoundTripPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    const std::vector<int>    cells_per_vessel = {5, 13};
    const std::vector<double> sent             = {0.1,
                                                  0.7,
                                                  0.2,
                                                  0.9,
                                                  0.4, // vessel 0
                                                  0.3,
                                                  0.8,
                                                  0.1,
                                                  0.6,
                                                  0.5,
                                                  0.9,
                                                  0.2,
                                                  0.7,
                                                  0.4,
                                                  0.8,
                                                  0.3,
                                                  0.6,
                                                  0.1}; // vessel 1
    ASSERT_EQ(sent.size(), 18u);

    // 1D to 3D.
    ASSERT_NO_THROW(problem.update_vessel_radius_data(sent, cells_per_vessel));

    // 3D to 1D, with the data held by the inclusions in the place of the
    // pressure.
    set_vessel_pressure_pointwise(problem, [&](unsigned int i) {
      return problem.inclusions.inclusions_data[i][3];
    });
    const Vector<double> returned(problem.vessel_pressure_pointwise);
    const auto           received =
      problem.split_pressure_over_dofs(cells_per_vessel, returned);

    ASSERT_EQ(received.size(), 2u);
    std::size_t k = 0;
    for (unsigned int vessel = 0; vessel < 2; ++vessel)
      {
        ASSERT_EQ(received[vessel].size(),
                  static_cast<std::size_t>(cells_per_vessel[vessel]));
        for (const double value : received[vessel])
          EXPECT_NEAR(value, sent[k++], 1e-12) << "vessel " << vessel;
      }
  });
}

// One value per vessel, as in mode 0: the vessel value is what the inclusions
// hold, and a single sample per vessel returns it.
TEST(CoupledElasticity, BOTH_ExchangeWithFlowModelPerVesselPoint)
{
  with_problem(point_parameters(), [](auto &problem) {
    problem.run_timestep0();
    ASSERT_NO_THROW(problem.update_vessel_radius_data({0.3, 0.7}));
    set_vessel_pressure_pointwise(problem, [&](unsigned int i) {
      return problem.inclusions.inclusions_data[i][3];
    });
    const Vector<double> returned(problem.vessel_pressure_pointwise);
    const auto received = problem.split_pressure_over_dofs({1, 1}, returned);
    ASSERT_EQ(received.size(), 2u);
    EXPECT_NEAR(received[0][0], 0.3, 1e-12);
    EXPECT_NEAR(received[1][0], 0.7, 1e-12);
  });
}

// Tensor-product coupling. The reduced grid has vertices x = -1, -0.5, 0,
// 0.5, 1; vessel 0 is [-1, 0] and vessel 1 is [0, 1]. Samples are at the 1D
// cell centres: -5/6, -1/2, -1/6 on vessel 0 and 1/4, 3/4 on vessel 1. The
// The wall data reaching the quadrature points are checked against the
// cell-centred profile with constant endpoint extension. The pressure profile
// is set independently, then interpolation to the same cell centres must
// return the samples times 2 k.
TEST(CoupledElasticity, BOTH_ExchangeWithFlowModelRoundTripTensorProduct)
{
  with_problem(
    two_vessel_tensor_parameters({multiplier_only}), [](auto &problem) {
      problem.run_timestep0();
      const std::vector<int>    cells_per_vessel = {3, 2};
      const std::vector<double> sent = {7. / 6., 1.5, 11. / 6., 2.25, 2.75};
      const auto wall_profile = [](const unsigned int vessel, const double x) {
        if (vessel == 0)
          {
            if (x <= -5. / 6.)
              return 7. / 6.;
            if (x <= -0.5)
              return 7. / 6. + x + 5. / 6.;
            if (x <= -1. / 6.)
              return 1.5 + x + 0.5;
            return 11. / 6.;
          }
        if (x <= 0.25)
          return 2.25;
        if (x <= 0.75)
          return 2.25 + x - 0.25;
        return 2.75;
      };
      const auto pressure_profile = [](const double x) { return 2. + x; };

      // 1D to 3D.
      ASSERT_NO_THROW(
        problem.update_vessel_radius_data(sent, cells_per_vessel));
      check_tensor_wall_data(problem,
                             [&](unsigned int vessel, const Point<3> &p) {
                               return wall_profile(vessel, p[0]);
                             });

      // 3D to 1D.
      const auto &reduced_dh =
        problem.tensor_product_coupling->get_dof_handler();
      {
        auto           &lambda = problem.locally_relevant_solution.block(1);
        LA::MPI::Vector owned(lambda.locally_owned_elements(), MPI_COMM_WORLD);
        VectorTools::interpolate(
          reduced_dh,
          FunctionFromFunctionObjects<3>(
            {[&](const Point<3> &p) { return pressure_profile(p[0]); },
             [&](const Point<3> &p) { return pressure_profile(p[0]); }}),
          owned);
        lambda = owned;
      }
      problem.compute_pressure_at_immersed_surface();

      const Vector<double> returned(problem.vessel_pressure_pointwise);
      auto                 sorted = gather(problem.vessel_pressure_pointwise);
      std::sort(sorted.begin(), sorted.end());
      const double k = sorted[0] / (2. * pressure_profile(-1.));
      EXPECT_NEAR(k, 0.5, 3e-2);

      const auto received =
        problem.split_pressure_over_dofs(cells_per_vessel, returned);
      ASSERT_EQ(received.size(), 2u);
      std::size_t n = 0;
      for (unsigned int vessel = 0; vessel < 2; ++vessel)
        {
          ASSERT_EQ(received[vessel].size(),
                    static_cast<std::size_t>(cells_per_vessel[vessel]));
          for (const double value : received[vessel])
            EXPECT_NEAR(value, 2. * k * sent[n++], 1e-12)
              << "vessel " << vessel;
        }
    });
}

#endif
