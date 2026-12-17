#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/arguments.hpp>
#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "test_common.hpp"

// adapt_to_initial_condition throws with several MPI processes; with one, it runs as without MPI.
#ifdef SAMURAI_WITH_MPI
#define SKIP_WITH_SEVERAL_PROCESSES()                                              \
    if (boost::mpi::communicator{}.size() > 1)                                     \
    {                                                                              \
        GTEST_SKIP() << "adapt_to_initial_condition runs on one MPI process only"; \
    }
#else
#define SKIP_WITH_SEVERAL_PROCESSES()
#endif

namespace samurai
{
    namespace
    {
        constexpr std::size_t min_level = 2;

        // The max level of the comparisons, so that the uniform mesh at the max level stays small.
        template <std::size_t dim>
        constexpr std::size_t max_level = dim == 1 ? 12 : (dim == 2 ? 8 : 5);

        template <std::size_t dim>
        double sq_dist(const auto& x, const std::array<double, 3>& c)
        {
            double r2 = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                r2 += (x[d] - c[d]) * (x[d] - c[d]);
            }
            return r2;
        }

        // The initial conditions of the comparisons: smooth, steep, and structures that the quadrature
        // points of the coarse levels do not see.
        template <std::size_t dim>
        auto initial_conditions()
        {
            using point_t = xt::xtensor_fixed<double, xt::xshape<dim>>;
            using f_t     = double (*)(const point_t&);
            return std::vector<std::pair<const char*, f_t>>{
                {"bump",
                 [](const point_t& x)
                 {
                     return std::exp(-50. * sq_dist<dim>(x, {0.4, 0.4, 0.45}));
                 }},
                {"front",
                 [](const point_t& x)
                 {
                     return std::tanh((std::sqrt(sq_dist<dim>(x, {0.4, 0.45, 0.5})) - 0.25) / 0.01);
                 }},
                // Thinner than the gap between the quadrature points of the coarse cells.
                {"thin slab",
                 [](const point_t& x)
                 {
                     return std::abs(x[0] - 0.5003) < 2e-3 ? 1. : 0.;
                 }},
                // A whole number of periods per cell of the coarse levels: their averages are all equal.
                {"aliased sine",
                 [](const point_t& x)
                 {
                     return std::sin(2. * std::numbers::pi * 8. * x[0] + 0.3);
                 }},
                // Across the corner of the domain, seen through the periodic boundaries when there are.
                {"corner bump",
                 [](const point_t& x)
                 {
                     double r2 = 0.;
                     for (std::size_t d = 0; d < dim; ++d)
                     {
                         double dx = x[d] - 0.03;
                         dx -= std::round(dx);
                         r2 += dx * dx;
                     }
                     return std::exp(-200. * r2);
                 }},
                // Across the boundary of a block of level 1.
                {"step on the block boundary",
                 [](const point_t& x)
                 {
                     return x[dim - 1] < 0.5 ? 0. : 1.;
                 }},
            };
        }

        template <std::size_t dim>
        auto make_config(bool periodic, std::size_t start_level)
        {
            return mesh_config<dim>().min_level(min_level).max_level(max_level<dim>).start_level(start_level).periodic(periodic).disable_args_parse();
        }

        template <std::size_t dim, class Config>
        auto unit_box_mesh(const Config& config)
        {
            return mra::make_mesh(Box<double, dim>{xt::zeros<double>({dim}), xt::ones<double>({dim})}, config);
        }

        // The cells and the values of an adapted field, comparable with operator==.
        template <class Field>
        auto cells_and_values(const Field& u)
        {
            using mesh_id_t = typename Field::mesh_t::mesh_id_t;
            std::vector<double> values;
            for_each_cell(u.mesh(),
                          [&](const auto& cell)
                          {
                              if constexpr (Field::is_scalar)
                              {
                                  values.push_back(u[cell]);
                              }
                              else
                              {
                                  for (std::size_t c = 0; c < Field::n_comp; ++c)
                                  {
                                      values.push_back(u[cell][c]);
                                  }
                              }
                          });
            return std::make_pair(u.mesh()[mesh_id_t::cells], values);
        }

        // The adaptation to `f` of a scalar field on the unit box.
        template <std::size_t dim, class Function>
        auto adapt(const Function& f, bool periodic, std::size_t start_level, const initial_condition_blocks& blocks, double eps = 1e-3)
        {
            auto mesh = unit_box_mesh<dim>(make_config<dim>(periodic, start_level));
            auto u    = make_scalar_field<double>("u", mesh);
            if (!periodic)
            {
                make_bc<Neumann<1>>(u, 0.);
            }
            auto mra_config = samurai::mra_config().epsilon(eps);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        }

        constexpr initial_condition_blocks uniform{.level = 0};

        // Sets args::refine_boundary for its lifetime.
        class refine_boundary_guard
        {
          public:

            explicit refine_boundary_guard(bool value)
            {
                args::refine_boundary = value;
            }

            ~refine_boundary_guard()
            {
                args::refine_boundary = m_saved;
            }

            refine_boundary_guard(const refine_boundary_guard&)            = delete;
            refine_boundary_guard& operator=(const refine_boundary_guard&) = delete;
            refine_boundary_guard(refine_boundary_guard&&)                 = delete;
            refine_boundary_guard& operator=(refine_boundary_guard&&)      = delete;

          private:

            bool m_saved = args::refine_boundary;
        };

        // The default prediction, counting its calls.
        struct counting_prediction
        {
            int calls = 0;

            auto operator()(auto& new_field, const auto& old_field)
            {
                ++calls;
                return prediction<1, true>(new_field, old_field);
            }
        };

        // Same, but move-only: it cannot be copied into the adaptation of a block.
        struct move_only_prediction
        {
            std::unique_ptr<int> move_only;
            int* calls;

            auto operator()(auto& new_field, const auto& old_field)
            {
                ++*calls;
                return prediction<1, true>(new_field, old_field);
            }
        };

        // The square distance to `c`, for a point or a box.
        template <std::size_t dim>
        auto square_distance(const auto& x, const std::array<double, 3>& c)
        {
            auto r2 = (x[0] - c[0]) * (x[0] - c[0]);
            for (std::size_t d = 1; d < dim; ++d)
            {
                r2 += (x[d] - c[d]) * (x[d] - c[d]);
            }
            return r2;
        }

        // The adaptation to `f` of a scalar field on the unit box, from the uniform mesh at the max level,
        // and with f marked box_evaluable: both results, cells and values.
        template <std::size_t dim, class Function>
        auto uniform_and_lazy(const Function& f, bool periodic, std::size_t min, double eps)
        {
            auto run = [&](const auto& initial_condition, const initial_condition_blocks& blocks)
            {
                auto config = mesh_config<dim>().min_level(min).max_level(max_level<dim>).periodic(periodic).disable_args_parse();
                auto mesh   = unit_box_mesh<dim>(config);
                auto u      = make_scalar_field<double>("u", mesh);
                if (!periodic)
                {
                    make_bc<Neumann<1>>(u, 0.);
                }
                auto mra_config = samurai::mra_config().epsilon(eps);
                make_MRAdapt(u).adapt_to_initial_condition(mra_config, initial_condition, blocks);
                return cells_and_values(u);
            };
            return std::make_pair(run(f, uniform), run(box_evaluable(f), {}));
        }

        // Runs `check(name, f)` on initial conditions written once for points and boxes: plateaus with
        // given or computed values, a front that saturates, and a smooth function without plateau.
        template <std::size_t dim, class Check>
        void for_each_box_evaluable_condition(Check&& check)
        {
            check("sphere",
                  [](const auto& x)
                  {
                      return square_distance<dim>(x, {0.4, 0.45, 0.5}) < 0.09 ? 1000.1 : 0.1;
                  });
            check("nested spheres",
                  [](const auto& x)
                  {
                      const auto r2 = square_distance<dim>(x, {0.5, 0.5, 0.5});
                      return r2 < 0.04 ? 3. : (r2 < 0.16 ? 2. : 1.);
                  });
            check("riemann",
                  [](const auto& x)
                  {
                      const double rho = x[0] < 0.5 ? 1. : 0.125;
                      const double p   = x[0] < 0.5 ? 1. : 0.1;
                      const double u   = x[dim - 1] < 0.37 ? 0.75 : -0.3;
                      return p / 0.4 + 0.5 * rho * u * u;
                  });
            check("faces on the grid",
                  [](const auto& x)
                  {
                      return x[0] >= 0.25 && x[0] < 0.75 ? 1. : 0.;
                  });
            check("oblique",
                  [](const auto& x)
                  {
                      return x[0] + 0.7 * x[dim - 1] < 0.61 ? -1.5 : 3.25;
                  });
            check("corner",
                  [](const auto& x)
                  {
                      auto r2 = 0. * x[0];
                      for (std::size_t d = 0; d < dim; ++d)
                      {
                          auto dx = x[d] - 0.03;
                          dx -= floor(dx + 0.5);
                          r2 += dx * dx;
                      }
                      return r2 < 0.01 ? 1. : 0.;
                  });
            check("front",
                  [](const auto& x)
                  {
                      return 0.5 * (1. + tanh((0.3 - sqrt(square_distance<dim>(x, {0.4, 0.45, 0.5}))) / 0.01));
                  });
            check("bump",
                  [](const auto& x)
                  {
                      return exp(-50. * square_distance<dim>(x, {0.4, 0.4, 0.45}));
                  });
        }
    }

    template <typename T>
    class adapt_initial_condition_test : public ::testing::Test
    {
    };

    using adapt_initial_condition_types = ::testing::
        Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 2>, std::integral_constant<std::size_t, 3>>;

    TYPED_TEST_SUITE(adapt_initial_condition_test, adapt_initial_condition_types, );

    // A multiresolution mesh built at its start level holds all its cells at that level.
    TYPED_TEST(adapt_initial_condition_test, mr_mesh_at_start_level)
    {
        static constexpr std::size_t dim = TypeParam::value;

        auto mesh       = unit_box_mesh<dim>(make_config<dim>(false, 3));
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        EXPECT_EQ(test::global_sum(mesh[mesh_id_t::cells][3].nb_cells()), std::size_t(1) << (3 * dim));
        EXPECT_EQ(test::global_sum(mesh.nb_cells(mesh_id_t::cells)), std::size_t(1) << (3 * dim));
    }

    // On a periodic domain, whatever the block layout and the start level, the result is that of the
    // uniform mesh at the max level, cells and values bit for bit. Not periodic, the domain has a
    // boundary: a layout set by the caller is refused, and the automatic layout, which computes the
    // uniform mesh, is checked from the min level.
    TYPED_TEST(adapt_initial_condition_test, blocks_give_the_result_of_the_uniform_mesh)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = TypeParam::value;
        constexpr std::size_t L          = max_level<dim>;

        // depth 2 with a halo of 1 is the smallest layout; the others mix levels and depths. In 3D, the
        // smallest layouts only, which already make hundreds of blocks.
        std::vector<initial_condition_blocks> layouts{
            {},
            {.level = 2, .depth = 2, .halo = 1},
            {.level = 1, .depth = L - 1},
        };
        if constexpr (dim < 3)
        {
            layouts.push_back({.level = 1, .depth = 3, .halo = 1});
            layouts.push_back({.level = L - 3, .depth = 3, .halo = 2});
        }
        for (bool periodic : {false, true})
        {
            for (const auto& [name, f] : initial_conditions<dim>())
            {
                const auto reference = adapt<dim>(f, periodic, L, uniform);
                for (std::size_t start_level : {min_level, L})
                {
                    for (const auto& blocks : layouts)
                    {
                        if (!periodic && (blocks.level != initial_condition_blocks::automatic || start_level == L))
                        {
                            // From the max level, the automatic layout runs the code of the reference.
                            if (blocks.level != initial_condition_blocks::automatic && start_level == min_level)
                            {
                                EXPECT_THROW(adapt<dim>(f, periodic, start_level, blocks), std::invalid_argument);
                            }
                            continue;
                        }
                        const auto result = adapt<dim>(f, periodic, start_level, blocks);
                        EXPECT_TRUE(result.first == reference.first)
                            << name << ", periodic " << periodic << ", start level " << start_level << ", blocks " << blocks.level << " "
                            << blocks.depth << " " << blocks.halo << ": the cells differ";
                        EXPECT_TRUE(result.second == reference.second)
                            << name << ", periodic " << periodic << ", start level " << start_level << ", blocks " << blocks.level << " "
                            << blocks.depth << " " << blocks.halo << ": the values differ";
                    }
                }
            }
        }
    }

    // A box_evaluable initial condition gives the result of the uniform mesh, cells and values bit for bit,
    // with thresholds large and below the detail of a constant field.
    TYPED_TEST(adapt_initial_condition_test, box_evaluable_gives_the_result_of_the_uniform_mesh)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = TypeParam::value;
        for_each_box_evaluable_condition<dim>(
            [](const char* name, const auto& f)
            {
                for (bool periodic : {false, true})
                {
                    for (std::size_t min : {std::size_t{0}, std::size_t{1}, min_level})
                    {
                        for (double eps : {1e-3, 1e-15})
                        {
                            const auto [reference, lazy] = uniform_and_lazy<dim>(f, periodic, min, eps);
                            EXPECT_TRUE(lazy.first == reference.first)
                                << name << ", periodic " << periodic << ", min level " << min << ", eps " << eps << ": the cells differ";
                            EXPECT_TRUE(lazy.second == reference.second)
                                << name << ", periodic " << periodic << ", min level " << min << ", eps " << eps << ": the values differ";
                        }
                    }
                }
            });
    }

    // A cell of the max level holds the cell average of the initial condition, a coarser cell the field
    // projection of the averages of its descendants of the max level, summed in the order of
    // detail::project_cell. No value is a quadrature over a coarse cell.
    TYPED_TEST(adapt_initial_condition_test, values_are_projections_of_the_max_level_averages)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = TypeParam::value;
        if constexpr (dim < 3)
        {
            constexpr std::size_t L = max_level<dim>;
            auto mesh               = unit_box_mesh<dim>(make_config<dim>(false, min_level));
            auto u                  = make_scalar_field<double>("u", mesh);
            const auto f            = initial_conditions<dim>()[1].second;
            auto mra_config         = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f);

            using cell_t    = typename decltype(mesh)::cell_t;
            using indices_t = typename cell_t::indices_t;
            const GaussLegendre<7> quadrature;
            const auto origin    = mesh.origin_point();
            const double scaling = mesh.scaling_factor();

            auto value = [&](auto&& self, std::size_t level, const indices_t& indices) -> double
            {
                if (level == L)
                {
                    return quadrature.template average<1>(cell_t(origin, scaling, level, indices, 0), f);
                }
                auto child = [&](int di, int dj)
                {
                    indices_t c = 2 * indices;
                    c[0] += di;
                    if constexpr (dim == 2)
                    {
                        c[1] += dj;
                    }
                    return self(self, level + 1, c);
                };
                double sum = 0;
                sum += child(0, 0) + child(1, 0);
                if constexpr (dim == 2)
                {
                    sum += child(0, 1) + child(1, 1);
                }
                return sum * (1. / static_cast<double>(std::size_t{1} << dim));
            };

            bool coarse_cells = false;
            bool exact        = true;
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              coarse_cells = coarse_cells || cell.level < L;
                              exact        = exact && u[cell] == value(value, cell.level, cell.indices);
                          });
            EXPECT_TRUE(coarse_cells);
            EXPECT_TRUE(exact);
        }
    }

    // A vector field.
    TEST(adapt_initial_condition, vector_field)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        auto run                         = [](const initial_condition_blocks& blocks)
        {
            auto mesh = unit_box_mesh<dim>(make_config<dim>(true, min_level));
            auto u    = make_vector_field<double, 2>("u", mesh);
            auto f    = [](const auto& x)
            {
                return xt::xtensor_fixed<double, xt::xshape<2>>{std::exp(-50. * sq_dist<dim>(x, {0.4, 0.4, 0.})), x[0] < 0.3 ? 1. : 0.};
            };
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        };
        const auto reference = run(uniform);
        EXPECT_TRUE(run({}) == reference);
        EXPECT_TRUE(run({.level = 2, .depth = 2, .halo = 1}) == reference);
    }

    // A domain with a boundary, around which blocks give fewer cells than the uniform mesh, with the
    // default halo too: around the hole, 1944 cells instead of 1968 for the blocks of level 4 and depth
    // 2, eps 1e-1, Neumann<1>.
    auto adapt_with_a_boundary(bool hole, int stencil_radius, const initial_condition_blocks& blocks, double eps, auto make_condition)
    {
        static constexpr std::size_t dim = 2;
        DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        if (hole)
        {
            domain.remove({0.25, 0.25}, {0.75, 0.75});
        }
        auto config = mesh_config<dim>().min_level(4).max_level(8).scaling_factor(1.).max_stencil_radius(stencil_radius).disable_args_parse();
        auto mesh = mra::make_mesh(domain, config);
        auto u    = make_scalar_field<double>("u", mesh);
        make_condition(u);
        auto f = [](const auto& x)
        {
            return std::tanh((x[0] - 0.23) / 0.01);
        };
        auto mra_config = samurai::mra_config().epsilon(eps);
        make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
        return cells_and_values(u);
    }

    // On a domain with a boundary, the outer ghosts come from the coarser levels and depend on cells far
    // from any block: a layout set by the caller is refused, whatever the boundary conditions. The
    // automatic layout is the uniform path there, see resolves_no_block_on_a_domain_with_a_boundary.
    TEST(adapt_initial_condition, blocks_are_refused_on_a_domain_with_a_boundary)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        auto check = [](int stencil_radius, auto make_condition)
        {
            for (bool hole : {false, true})
            {
                for (const initial_condition_blocks blocks : {
                         initial_condition_blocks{.level = 4, .depth = 2},
                         initial_condition_blocks{.level = 2, .depth = 4, .halo = 6},
                         initial_condition_blocks{.level = 3, .depth = 3, .halo = 1}
                })
                {
                    EXPECT_THROW(adapt_with_a_boundary(hole, stencil_radius, blocks, 1e-1, make_condition), std::invalid_argument);
                }
            }
        };
        check(1,
              [](auto& u)
              {
                  make_bc<Neumann<1>>(u, 0.);
              });
        check(1,
              [](auto& u)
              {
                  make_bc<Dirichlet<1>>(u, 1.);
              });
        check(2,
              [](auto& u)
              {
                  make_bc<Dirichlet<2>>(u, 1.);
              });
        check(3,
              [](auto& u)
              {
                  make_bc<Dirichlet<3>>(u, 1.);
              });
        check(4,
              [](auto& u)
              {
                  make_bc<Dirichlet<4>>(u, 1.);
              });
    }

    // box_evaluable on a domain with a hole, where blocks are refused: the lazy path gives the result
    // of the uniform mesh too.
    TEST(adapt_initial_condition, box_evaluable_on_a_domain_with_a_hole)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        static constexpr std::size_t dim = 2;
        auto run                         = [](const auto& initial_condition)
        {
            DomainBuilder<dim> domain({0., 0.}, {1., 1.});
            domain.remove({0.25, 0.25}, {0.75, 0.75});
            auto config = mesh_config<dim>().min_level(4).max_level(8).scaling_factor(1.).disable_args_parse();
            auto mesh   = mra::make_mesh(domain, config);
            auto u      = make_scalar_field<double>("u", mesh);
            make_bc<Neumann<1>>(u, 0.);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, initial_condition);
            return cells_and_values(u);
        };
        auto f = [](const auto& x)
        {
            return tanh((x[0] - 0.6) / 0.01);
        };
        EXPECT_TRUE(run(box_evaluable(f)) == run(f));
    }

    // Periodic in every direction, a domain with a hole still has a boundary. DomainBuilder is not
    // periodic: the domain is the cells of level 4 of the unit square but a square hole.
    TEST(adapt_initial_condition, a_hole_is_a_boundary_of_a_periodic_domain)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        CellList<dim> cells;
        for (int j = 0; j < 16; ++j)
        {
            if (j >= 4 && j < 12)
            {
                cells[4][{j}].add_interval({0, 4});
                cells[4][{j}].add_interval({12, 16});
            }
            else
            {
                cells[4][{j}].add_interval({0, 16});
            }
        }
        auto mesh = mra::make_mesh(cells, mesh_config<dim>().min_level(4).max_level(7).periodic(true).disable_args_parse());
        auto u    = make_scalar_field<double>("u", mesh);
        make_bc<Neumann<1>>(u, 0.);
        auto mra_config = samurai::mra_config().epsilon(1e-3);
        const auto f    = initial_conditions<dim>()[1].second;
        try
        {
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, {.level = 3, .depth = 2});
            ADD_FAILURE() << "blocks accepted on a domain with a hole";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("without boundary"), std::string::npos) << e.what();
        }
    }

    // With --refine-boundary, the automatic layout keeps the boundary at the max level as the uniform
    // mesh does.
    TEST(adapt_initial_condition, refine_boundary)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        const refine_boundary_guard guard(true);
        const auto f         = initial_conditions<dim>()[0].second;
        const auto reference = adapt<dim>(f, false, min_level, uniform);
        EXPECT_TRUE(adapt<dim>(f, false, min_level, {}) == reference);
        const auto step = [](const auto& x)
        {
            return x[0] < 0.3 ? 1. : 0.;
        };
        EXPECT_TRUE(adapt<dim>(box_evaluable(step), false, min_level, {}) == adapt<dim>(step, false, min_level, uniform));
    }

    // The blocks call the prediction function of the adaptation, not a copy: one passed as an lvalue is
    // the caller's object, and a move-only one is accepted.
    TEST(adapt_initial_condition, prediction_function_is_shared_with_the_blocks)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        constexpr initial_condition_blocks blocks{.level = 2, .depth = 2, .halo = 1};
        const auto f         = initial_conditions<dim>()[1].second;
        const auto reference = adapt<dim>(f, true, min_level, blocks);
        auto run             = [&](auto&& prediction_fn)
        {
            auto mesh       = unit_box_mesh<dim>(make_config<dim>(true, min_level));
            auto u          = make_scalar_field<double>("u", mesh);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(std::forward<decltype(prediction_fn)>(prediction_fn), u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        };

        // The move-only function is moved in once and counts every call; the lvalue sees as many calls
        // only if no block works on a copy of it.
        int move_only_calls = 0;
        EXPECT_TRUE(run(move_only_prediction{std::make_unique<int>(), &move_only_calls}) == reference);
        EXPECT_GT(move_only_calls, 0);

        counting_prediction counting;
        EXPECT_TRUE(run(counting) == reference);
        EXPECT_EQ(counting.calls, move_only_calls);
    }

    TEST(adapt_initial_condition, rejects_relative_details_and_invalid_blocks)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 1;
        auto mesh                        = unit_box_mesh<dim>(make_config<dim>(true, min_level));
        auto u                           = make_scalar_field<double>("u", mesh);
        auto adaptation                  = make_MRAdapt(u);
        const auto f                     = initial_conditions<dim>()[0].second;

        auto relative = samurai::mra_config().relative_detail(true);
        EXPECT_THROW(adaptation.adapt_to_initial_condition(relative, f), std::invalid_argument);

        auto mra_config = samurai::mra_config();
        EXPECT_THROW(adaptation.adapt_to_initial_condition(mra_config, f, {.level = 2, .depth = 1}), std::invalid_argument);
        EXPECT_THROW(adaptation.adapt_to_initial_condition(mra_config, f, {.level = 2, .depth = 2, .halo = 0}), std::invalid_argument);
        EXPECT_THROW(adaptation.adapt_to_initial_condition(mra_config, f, {.level = 8, .depth = 5}), std::invalid_argument);
        EXPECT_THROW(adaptation.adapt_to_initial_condition(mra_config, f, {.level = 1, .depth = 2}), std::invalid_argument);
    }

    // The halo must hold the prediction stencil radius: a smaller one is rejected before any computation.
    // The block layout is checked alone, as the boundary ghosts support a radius of 1 only.
    TEST(adapt_initial_condition, rejects_a_halo_smaller_than_the_prediction_stencil)
    {
        EXPECT_THROW(detail::resolve_initial_condition_blocks({.level = 2, .depth = 3, .halo = 1}, 2, 12, 2, false), std::invalid_argument);
        EXPECT_TRUE(detail::resolve_initial_condition_blocks({.level = 2, .depth = 3, .halo = 2}, 2, 12, 2, false).has_value());
        EXPECT_TRUE(detail::resolve_initial_condition_blocks({.level = 2, .depth = 3, .halo = 1}, 2, 12, 1, false).has_value());
    }

    // On a domain with a boundary, the automatic layout gives no block and a layout set by the caller
    // is refused, whatever its halo.
    TEST(adapt_initial_condition, resolves_no_block_on_a_domain_with_a_boundary)
    {
        EXPECT_FALSE(detail::resolve_initial_condition_blocks({}, 2, 12, 1, true).has_value());
        EXPECT_FALSE(detail::resolve_initial_condition_blocks({.halo = 6}, 2, 12, 1, true).has_value());
        EXPECT_THROW(detail::resolve_initial_condition_blocks({.level = 2, .depth = 3, .halo = 6}, 2, 12, 1, true), std::invalid_argument);
        EXPECT_THROW(detail::resolve_initial_condition_blocks({.depth = 3}, 2, 12, 1, true), std::invalid_argument);
    }

    // Sets args::min_level and args::start_level, as --min-level and --start-level do, for its lifetime.
    class level_arguments_guard
    {
      public:

        level_arguments_guard(std::size_t min_level_arg, std::size_t start_level_arg)
        {
            args::min_level   = min_level_arg;
            args::start_level = start_level_arg;
        }

        ~level_arguments_guard()
        {
            args::min_level   = m_min_level;
            args::start_level = m_start_level;
        }

        level_arguments_guard(const level_arguments_guard&)            = delete;
        level_arguments_guard& operator=(const level_arguments_guard&) = delete;
        level_arguments_guard(level_arguments_guard&&)                 = delete;
        level_arguments_guard& operator=(level_arguments_guard&&)      = delete;

      private:

        std::size_t m_min_level   = args::min_level;
        std::size_t m_start_level = args::start_level;
    };

    // With --min-level and --start-level on the command line, the mesh of the call reads them, the
    // meshes of the blocks keep their own levels: the result is still that of the uniform mesh.
    TEST(adapt_initial_condition, command_line_levels)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        const level_arguments_guard guard(min_level, min_level);
        const auto f = initial_conditions<dim>()[1].second;
        auto run     = [&](const initial_condition_blocks& blocks)
        {
            auto config = mesh_config<dim>().min_level(min_level + 1).max_level(max_level<dim>).periodic(true);
            auto mesh   = unit_box_mesh<dim>(config);
            EXPECT_EQ(mesh.min_level(), min_level);
            auto u          = make_scalar_field<double>("u", mesh);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        };
        const auto reference = run(uniform);
        EXPECT_TRUE(run({.level = 3, .depth = 3, .halo = 1}) == reference);
        EXPECT_TRUE(run({.level = 2, .depth = 2, .halo = 1}) == reference);
    }

    // With equal min and max levels, the mesh is uniform and holds the cell averages.
    TEST(adapt_initial_condition, single_level)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        auto mesh       = unit_box_mesh<1>(mesh_config<1>().min_level(4).max_level(4).disable_args_parse());
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        auto u          = make_scalar_field<double>("u", mesh);
        auto mra_config = samurai::mra_config();
        auto f          = [](const auto& x)
        {
            return std::exp(-50. * sq_dist<1>(x, {0.4, 0., 0.}));
        };
        make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, GaussLegendre<1>{});
        EXPECT_EQ(mesh.nb_cells(mesh_id_t::cells), 16);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_EQ(u[cell], f(cell.center()));
                      });
    }
}
