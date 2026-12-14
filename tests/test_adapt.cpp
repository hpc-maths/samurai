// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/algorithm/update.hpp>
#include <samurai/amr/mesh.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "test_common.hpp"

namespace samurai
{

    template <typename T>
    class adapt_test : public ::testing::Test
    {
    };

#if __GNUC__ == 11
    // The 3d case is broken for gcc-11.4 with gtest for release build type and only in gtest. It works outside...
    using adapt_test_types = ::testing::Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 2>>; //,
                                                                                                                               // std::integral_constant<std::size_t,
                                                                                                                               // 3>>;
#else
    using adapt_test_types = ::testing::
        Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 2>, std::integral_constant<std::size_t, 3>>;
#endif

    TYPED_TEST_SUITE(adapt_test, adapt_test_types, );

    TYPED_TEST(adapt_test, mutliple_fields)
    {
        static constexpr std::size_t dim = TypeParam::value;

        using box_t   = Box<double, dim>;
        auto mesh_cfg = mesh_config<dim>().min_level(2).max_level(4);
        auto mesh     = mra::make_mesh(box_t{xt::zeros<double>({dim}), xt::ones<double>({dim})}, mesh_cfg);
        auto u_1      = make_scalar_field<double>("u_1", mesh);
        auto u_2      = make_vector_field<double, 3>("u_2", mesh);
        auto u_3      = make_vector_field<double, 2>("u_3", mesh);

        auto adapt      = make_MRAdapt(u_1, u_2, u_3);
        auto mra_config = samurai::mra_config().regularity(2.);
        adapt(mra_config);

        // After adaptation the fields must live on the new mesh topology.
        EXPECT_EQ(u_1.array().size(), u_1.mesh().nb_cells());
        EXPECT_EQ(u_2.array().size(), u_2.mesh().nb_cells() * u_2.n_comp);
        EXPECT_EQ(u_3.array().size(), u_3.mesh().nb_cells() * u_3.n_comp);
    }

    // With min_level 0, the adaptation coarsens the smooth part of the field down to level 0 while
    // keeping finer cells around a narrow bump. Building the mesh with cells at level 0 used to index
    // the cell list at level 0 - 1 and crash.
    TYPED_TEST(adapt_test, level_0_cells)
    {
        static constexpr std::size_t dim = TypeParam::value;
        constexpr std::size_t max_level  = 3;

        using box_t = Box<double, dim>;
        // A scaling factor of 1 gives 8 cells per direction at level 0.
        auto mesh_cfg = mesh_config<dim>().min_level(0).max_level(max_level).scaling_factor(1.).disable_args_parse();
        auto mesh     = mra::make_mesh(box_t{xt::zeros<double>({dim}), 8. * xt::ones<double>({dim})}, mesh_cfg);
        auto u        = make_scalar_field<double>("u", mesh);

        auto init = [&]()
        {
            u.resize();
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              const auto x = cell.center();
                              double r2    = 0.;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  r2 += (x[d] - 1.) * (x[d] - 1.);
                              }
                              u[cell] = 1. + std::exp(-r2 / 0.01);
                          });
        };
        init();

        auto adapt      = make_MRAdapt(u);
        auto mra_config = samurai::mra_config().epsilon(1e-3);
        adapt(mra_config);

        using mesh_id_t  = typename decltype(mesh)::mesh_id_t;
        auto nb_cells_at = [&](std::size_t level)
        {
            return test::global_sum(mesh[mesh_id_t::cells][level].nb_cells());
        };
        EXPECT_GT(nb_cells_at(0), 0);
        EXPECT_GT(nb_cells_at(max_level), 0);

        // The ghosts of the adapted mesh can be filled, and a second adaptation runs on it.
        init();
        update_ghost_mr(u);
        bool all_finite = true;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          all_finite = all_finite && std::isfinite(u[cell]);
                      });
        EXPECT_EQ(test::global_min(static_cast<int>(all_finite)), 1);

        adapt(mra_config);
        EXPECT_GT(nb_cells_at(0), 0);
        EXPECT_EQ(u.array().size(), mesh.nb_cells());
    }

    // The AMR counterpart of level_0_cells: the mesh starts with all its cells at level 0 and the AMR
    // adaptation refines them around a narrow bump, so that cells at level 0 sit next to finer ones.
    // Building an AMR mesh with cells at level 0, and filling its ghosts, used to read level 0 - 1. The
    // read is out of bounds but usually harmless in a release build: a build with _GLIBCXX_ASSERTIONS
    // or AddressSanitizer aborts on it.
    TYPED_TEST(adapt_test, amr_level_0_cells)
    {
        static constexpr std::size_t dim = TypeParam::value;
        constexpr std::size_t max_level  = 3;

        using box_t = Box<double, dim>;
        // A scaling factor of 1 gives 8 cells per direction at level 0.
        auto mesh_cfg = mesh_config<dim>().min_level(0).max_level(max_level).start_level(0).scaling_factor(1.).disable_args_parse();
        auto mesh     = amr::make_mesh(box_t{xt::zeros<double>({dim}), 8. * xt::ones<double>({dim})}, mesh_cfg);
        auto u        = make_scalar_field<double>("u", mesh);
        auto tag      = make_scalar_field<int>("tag", mesh);

        xt::xtensor<int, 2> stencil = xt::zeros<int>({2 * dim, dim});
        for (std::size_t d = 0; d < dim; ++d)
        {
            stencil(2 * d, d)     = 1;
            stencil(2 * d + 1, d) = -1;
        }

        double center = 1.;
        auto distance = [&](const auto& cell)
        {
            const auto x = cell.center();
            double r2    = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                r2 += (x[d] - center) * (x[d] - center);
            }
            return std::sqrt(r2);
        };
        auto init = [&]()
        {
            u.resize();
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              const double r = distance(cell);
                              u[cell]        = 1. + std::exp(-r * r / 0.01);
                          });
        };

        // Refine the cells closer to the bump than their length up to max_level, keep the others.
        auto adapt = [&]()
        {
            for (std::size_t ite = 0; ite <= max_level + 1; ++ite)
            {
                update_ghost(u);
                tag.resize();
                for_each_cell(mesh,
                              [&](const auto& cell)
                              {
                                  const bool refine = distance(cell) < cell.length && cell.level < max_level;
                                  tag[cell]         = static_cast<int>(refine ? CellFlag::refine : CellFlag::keep);
                              });
                graduation(tag, stencil);
                if (update_field(tag, u))
                {
                    return true;
                }
            }
            return false;
        };

        using mesh_id_t  = typename decltype(mesh)::mesh_id_t;
        auto nb_cells_at = [&](std::size_t level)
        {
            return test::global_sum(mesh[mesh_id_t::cells][level].nb_cells());
        };
        auto all_finite = [&]()
        {
            bool finite = true;
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              finite = finite && std::isfinite(u[cell]);
                          });
            return test::global_min(static_cast<int>(finite)) == 1;
        };

        init();
        EXPECT_TRUE(adapt());
        EXPECT_GT(nb_cells_at(0), 0);
        EXPECT_GT(nb_cells_at(max_level), 0);
        EXPECT_TRUE(all_finite());

        // The ghosts of the adapted mesh can be filled, and a second adaptation runs on it.
        init();
        update_ghost(u);
        EXPECT_TRUE(all_finite());

        center = 2.;
        EXPECT_TRUE(adapt());
        EXPECT_GT(nb_cells_at(0), 0);
        EXPECT_GT(nb_cells_at(max_level), 0);
        EXPECT_EQ(u.array().size(), mesh.nb_cells());
        EXPECT_TRUE(all_finite());
    }

    TEST(mra_config_test, max_iterations)
    {
        auto cfg = mra_config();
        EXPECT_EQ(cfg.max_iterations(), std::numeric_limits<std::size_t>::max());

        // The setter returns the configuration, so that it chains with the other ones.
        auto& chained = cfg.epsilon(1e-2).max_iterations(1).regularity(2.);
        EXPECT_EQ(&chained, &cfg);
        EXPECT_EQ(cfg.max_iterations(), 1);
        EXPECT_DOUBLE_EQ(cfg.epsilon(), 1e-2);
        EXPECT_DOUBLE_EQ(cfg.regularity(), 2.);

        EXPECT_THROW(cfg.max_iterations(0), std::invalid_argument);
        EXPECT_EQ(cfg.max_iterations(), 1); // a rejected value leaves the configuration untouched
    }

    namespace
    {
        constexpr std::size_t one_pass_min_level = 3;
        constexpr std::size_t one_pass_max_level = 7;

        // A Gaussian bump that moves by one finest cell per step along x and half a cell along y.
        template <class Field>
        void fill_bump(Field& u, double t)
        {
            const double dx = 1. / static_cast<double>(1 << one_pass_max_level);
            const double cx = 0.3 + t * dx;
            const double cy = 0.4 + 0.5 * t * dx;
            for_each_cell(u.mesh(),
                          [&](const auto& cell)
                          {
                              const auto x    = cell.center();
                              const double r2 = (x[0] - cx) * (x[0] - cx) + (x[1] - cy) * (x[1] - cy);
                              u[cell]         = std::exp(-r2 / 0.004);
                          });
        }

        // The solution on the uniform grid of the finest level (piecewise constant on the cells).
        template <class Field>
        std::vector<double> to_finest_grid(const Field& u)
        {
            const std::size_t n = std::size_t(1) << one_pass_max_level;
            std::vector<double> grid(n * n, 0.);
            for_each_cell(u.mesh(),
                          [&](const auto& cell)
                          {
                              const std::size_t ratio = std::size_t(1) << (one_pass_max_level - cell.level);
                              const std::size_t i0    = static_cast<std::size_t>(cell.indices[0]) * ratio;
                              const std::size_t j0    = static_cast<std::size_t>(cell.indices[1]) * ratio;
                              for (std::size_t j = j0; j < j0 + ratio; ++j)
                              {
                                  for (std::size_t i = i0; i < i0 + ratio; ++i)
                                  {
                                      grid[j * n + i] = u[cell];
                                  }
                              }
                          });
            return grid;
        }

        double l1_distance(const std::vector<double>& a, const std::vector<double>& b)
        {
            const double dx = 1. / static_cast<double>(1 << one_pass_max_level);
            double sum      = 0.;
            for (std::size_t k = 0; k < a.size(); ++k)
            {
                sum += std::abs(a[k] - b[k]);
            }
            return sum * dx * dx;
        }

        struct one_pass_result
        {
            std::vector<double> grid;
            bool level_jump_ok = true;
        };

        // Runs the adaptation as a time loop would: the field is advanced to the new time on the current
        // mesh, then the mesh is adapted. The level jump of every cell during one adaptation is checked.
        one_pass_result run_moving_bump(std::size_t max_iterations, double eps, std::size_t nsteps)
        {
            auto mesh_cfg = mesh_config<2>().min_level(one_pass_min_level).max_level(one_pass_max_level).disable_args_parse();
            auto mesh     = mra::make_mesh(
                Box<double, 2>{
                    {0., 0.},
                    {1., 1.}
            },
                mesh_cfg);
            using mesh_id_t = typename decltype(mesh)::mesh_id_t;
            auto u          = make_scalar_field<double>("u", mesh);

            auto adapt      = make_MRAdapt(u);
            auto mra_config = samurai::mra_config().epsilon(eps);

            fill_bump(u, 0.);
            adapt(mra_config); // initial adaptation: always iterated to the fixed point
            mra_config.max_iterations(max_iterations);

            one_pass_result result;
            for (std::size_t step = 1; step <= nsteps; ++step)
            {
                fill_bump(u, static_cast<double>(step));

                const auto old_cells = u.mesh()[mesh_id_t::cells]; // copy
                adapt(mra_config);
                const auto& new_cells = u.mesh()[mesh_id_t::cells];

                for (std::size_t l1 = one_pass_min_level; l1 <= one_pass_max_level; ++l1)
                {
                    for (std::size_t l2 = l1 + 2; l2 <= one_pass_max_level; ++l2)
                    {
                        // The cells that were at level l1 and are now at level l2, or the reverse.
                        for (auto&& [a, b] : {
                                 std::pair{&old_cells, &new_cells},
                                 std::pair{&new_cells, &old_cells}
                        })
                        {
                            bool empty = true;
                            auto set   = intersection((*a)[l1], (*b)[l2]).on(l2);
                            for_each_interval(set,
                                              [&](auto, auto&, auto&)
                                              {
                                                  empty = false;
                                              });
                            result.level_jump_ok = result.level_jump_ok && empty;
                        }
                    }
                }
            }
            fill_bump(u, static_cast<double>(nsteps));
            result.grid = to_finest_grid(u);
            return result;
        }
    }

    // One adaptation pass per step must not degrade the accuracy: its error against a finer-threshold
    // reference stays within 1 % of the one of the fixed point, and no cell changes by more than one
    // level during a step.
    TEST(adapt_one_pass, accuracy_and_level_jump)
    {
        constexpr double eps         = 1e-3;
        constexpr std::size_t nsteps = 12;

        const auto reference   = run_moving_bump(std::numeric_limits<std::size_t>::max(), eps / 16., nsteps);
        const auto fixed_point = run_moving_bump(std::numeric_limits<std::size_t>::max(), eps, nsteps);
        const auto one_pass    = run_moving_bump(1, eps, nsteps);

        EXPECT_TRUE(fixed_point.level_jump_ok);
        EXPECT_TRUE(one_pass.level_jump_ok);

        const double err_fixed_point = l1_distance(fixed_point.grid, reference.grid);
        const double err_one_pass    = l1_distance(one_pass.grid, reference.grid);
        EXPECT_GT(err_fixed_point, 0.);
        EXPECT_LE(err_one_pass, 1.01 * err_fixed_point);
    }

    namespace
    {
        constexpr std::size_t initial_min_level = 2;
        constexpr std::size_t initial_max_level = 7;

        // A Gaussian bump in [0, 1]^dim, off the centre so that it is not aligned with the coarse cells.
        template <std::size_t dim>
        double initial_bump(const auto& cell)
        {
            const auto x = cell.center();
            double r2    = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                r2 += (x[d] - 0.4) * (x[d] - 0.4);
            }
            return std::exp(-50. * r2);
        }

        // In 3D, the uniform mesh at level 7 would make the test slow.
        template <std::size_t dim>
        auto initial_mesh_config()
        {
            return mesh_config<dim>()
                .min_level(initial_min_level)
                .max_level(dim == 3 ? initial_max_level - 2 : initial_max_level)
                .disable_args_parse();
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
                              values.push_back(u[cell]);
                          });
            return std::make_pair(u.mesh()[mesh_id_t::cells], values);
        }
    }

    // A mesh built at its start level holds all its cells at that level, for a multiresolution mesh too.
    TYPED_TEST(adapt_test, mr_mesh_at_start_level)
    {
        static constexpr std::size_t dim = TypeParam::value;

        auto mesh       = unit_box_mesh<dim>(initial_mesh_config<dim>().start_level(3));
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        EXPECT_EQ(test::global_sum(mesh[mesh_id_t::cells][3].nb_cells()), std::size_t(1) << (3 * dim));
        EXPECT_EQ(test::global_sum(mesh.nb_cells(mesh_id_t::cells)), std::size_t(1) << (3 * dim));
    }

    // From a mesh uniform at the max level, the adaptation to an initial condition is the usual route:
    // set the field, then adapt. Both give the same cells and the same values.
    TYPED_TEST(adapt_test, initial_condition_from_max_level_is_the_usual_route)
    {
        static constexpr std::size_t dim = TypeParam::value;
        const auto config                = initial_mesh_config<dim>();
        auto mra_config                  = samurai::mra_config().epsilon(1e-3);

        auto usual_mesh = unit_box_mesh<dim>(config);
        auto usual_u    = make_scalar_field<double>("u", usual_mesh);
        for_each_cell(usual_mesh,
                      [&](const auto& cell)
                      {
                          usual_u[cell] = initial_bump<dim>(cell);
                      });
        auto usual_adapt = make_MRAdapt(usual_u);
        usual_adapt(mra_config);

        auto mesh  = unit_box_mesh<dim>(config);
        auto u     = make_scalar_field<double>("u", mesh);
        auto adapt = make_MRAdapt(u);
        adapt.adapt_to_initial_condition(mra_config,
                                         [&](const auto& cell)
                                         {
                                             u[cell] = initial_bump<dim>(cell);
                                         });

        EXPECT_TRUE(cells_and_values(u) == cells_and_values(usual_u));
    }

    // From a coarse mesh, the levels rise one at a time: the mesh never holds many more cells than the
    // adapted mesh, the cells at the max level hold the initial condition itself and not values predicted
    // from coarser cells, and the solution is as accurate as with the usual route from the max level.
    TEST(adapt_to_initial_condition, from_a_coarse_mesh)
    {
        static constexpr std::size_t dim = 2;
        auto mra_config                  = samurai::mra_config().epsilon(1e-3);

        auto usual_mesh = unit_box_mesh<dim>(initial_mesh_config<dim>());
        auto usual_u    = make_scalar_field<double>("u", usual_mesh);
        for_each_cell(usual_mesh,
                      [&](const auto& cell)
                      {
                          usual_u[cell] = initial_bump<dim>(cell);
                      });
        auto usual_adapt = make_MRAdapt(usual_u);
        usual_adapt(mra_config);

        auto mesh       = unit_box_mesh<dim>(initial_mesh_config<dim>().start_level(initial_min_level));
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        auto u          = make_scalar_field<double>("u", mesh);
        auto v          = make_scalar_field<double>("v", mesh); // follows the mesh only
        v.fill(1.);
        auto adapt                  = make_MRAdapt(u);
        std::size_t peak_cells      = 0;
        std::size_t max_level_calls = 0;
        adapt.adapt_to_initial_condition(
            mra_config,
            [&](const auto& cell)
            {
                peak_cells = std::max(peak_cells, mesh.nb_cells(mesh_id_t::cells));
                max_level_calls += (cell.level == initial_max_level) ? 1 : 0;
                u[cell] = initial_bump<dim>(cell);
            },
            v);

        const std::size_t nb_cells = mesh.nb_cells(mesh_id_t::cells);
        EXPECT_GT(mesh[mesh_id_t::cells][initial_max_level].nb_cells(), 0);
        EXPECT_LE(peak_cells, nb_cells + nb_cells / 10);
        EXPECT_LT(max_level_calls, (std::size_t(1) << (initial_max_level * dim)) / 4);
        EXPECT_EQ(u.array().size(), mesh.nb_cells());
        EXPECT_EQ(v.array().size(), mesh.nb_cells());

        bool exact = true;
        for_each_cell(mesh[mesh_id_t::cells][initial_max_level],
                      [&](const auto& cell)
                      {
                          exact = exact && u[cell] == initial_bump<dim>(cell);
                      });
        EXPECT_TRUE(exact);

        // The error against the initial condition at the centres of the cells of the max level, with the
        // value of a cell constant on it.
        auto l1_error = [](const auto& field)
        {
            const double dx = 1. / static_cast<double>(1 << initial_max_level);
            double error    = 0.;
            for_each_cell(
                field.mesh(),
                [&](const auto& cell)
                {
                    const std::size_t ratio = std::size_t(1) << (initial_max_level - cell.level);
                    for (std::size_t j = 0; j < ratio; ++j)
                    {
                        for (std::size_t i = 0; i < ratio; ++i)
                        {
                            const double x = (static_cast<double>(cell.indices[0] * static_cast<int>(ratio) + static_cast<int>(i)) + 0.5)
                                           * dx;
                            const double y = (static_cast<double>(cell.indices[1] * static_cast<int>(ratio) + static_cast<int>(j)) + 0.5)
                                           * dx;
                            const double r2 = (x - 0.4) * (x - 0.4) + (y - 0.4) * (y - 0.4);
                            error += std::abs(field[cell] - std::exp(-50. * r2));
                        }
                    }
                });
            return error * dx * dx;
        };
        EXPECT_LE(l1_error(u), 1.1 * l1_error(usual_u));
    }

    // With --refine-boundary, the cells along the boundary of the domain reach the max level from a coarse
    // mesh, where the usual route keeps them.
    TEST(adapt_to_initial_condition, refine_boundary)
    {
        static constexpr std::size_t dim = 2;
        const bool refine_boundary       = args::refine_boundary;
        args::refine_boundary            = true;

        auto mesh       = unit_box_mesh<dim>(initial_mesh_config<dim>().start_level(initial_min_level));
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        auto u          = make_scalar_field<double>("u", mesh);
        auto adapt      = make_MRAdapt(u);
        auto mra_config = samurai::mra_config().epsilon(1e-3);
        adapt.adapt_to_initial_condition(mra_config,
                                         [&](const auto& cell)
                                         {
                                             u[cell] = initial_bump<dim>(cell);
                                         });
        auto usual_mesh = unit_box_mesh<dim>(initial_mesh_config<dim>());
        auto usual_u    = make_scalar_field<double>("u", usual_mesh);
        for_each_cell(usual_mesh,
                      [&](const auto& cell)
                      {
                          usual_u[cell] = initial_bump<dim>(cell);
                      });
        auto usual_adapt = make_MRAdapt(usual_u);
        usual_adapt(mra_config);
        args::refine_boundary = refine_boundary;

        const auto radius = static_cast<std::size_t>(mesh.max_stencil_radius());
        DirectionVector<dim> direction;
        direction.fill(0);
        for (std::size_t d = 0; d < dim; ++d)
        {
            for (int side : {-1, 1})
            {
                direction(d) = side;
                // The layer of the max level is full, and no coarser cell lies in the layer of its level.
                std::size_t layer_cells = 0;
                auto max_level_layer    = domain_boundary_layer(mesh, initial_max_level, direction, radius);
                for_each_cell(mesh,
                              max_level_layer,
                              [&](const auto&)
                              {
                                  ++layer_cells;
                              });
                EXPECT_EQ(layer_cells, radius << initial_max_level);
                for (std::size_t level = initial_min_level; level < initial_max_level; ++level)
                {
                    auto layer = domain_boundary_layer(mesh, level, direction, radius);
                    for_each_cell(mesh,
                                  layer,
                                  [&](const auto& cell)
                                  {
                                      ADD_FAILURE() << "cell at level " << cell.level << " on the boundary";
                                  });
                }
                direction(d) = 0;
            }
        }
        // The usual route keeps the boundary layer of the max level and coarsens from there: both meshes
        // have about the same size.
        const auto nb_cells       = static_cast<double>(mesh.nb_cells(mesh_id_t::cells));
        const auto usual_nb_cells = static_cast<double>(usual_mesh.nb_cells(mesh_id_t::cells));
        EXPECT_NEAR(nb_cells, usual_nb_cells, 0.1 * usual_nb_cells);
    }

    // A cell at level 0 has no detail: the passes could never refine it.
    TEST(adapt_to_initial_condition, rejects_level_0)
    {
        auto mesh  = unit_box_mesh<1>(mesh_config<1>().min_level(0).max_level(4).start_level(0).scaling_factor(0.25).disable_args_parse());
        auto u     = make_scalar_field<double>("u", mesh);
        auto adapt = make_MRAdapt(u);
        auto mra_config = samurai::mra_config();
        auto set_u      = [&](const auto& cell)
        {
            u[cell] = initial_bump<1>(cell);
        };
        EXPECT_THROW(adapt.adapt_to_initial_condition(mra_config, set_u), std::invalid_argument);
    }

    // With equal min and max levels, the mesh cannot change: the field is set and nothing else happens.
    TEST(adapt_to_initial_condition, single_level)
    {
        auto mesh       = unit_box_mesh<1>(mesh_config<1>().min_level(4).max_level(4).disable_args_parse());
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        auto u          = make_scalar_field<double>("u", mesh);
        auto adapt      = make_MRAdapt(u);
        auto mra_config = samurai::mra_config();
        adapt.adapt_to_initial_condition(mra_config,
                                         [&](const auto& cell)
                                         {
                                             u[cell] = initial_bump<1>(cell);
                                         });
        EXPECT_EQ(mesh.nb_cells(mesh_id_t::cells), 16);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_EQ(u[cell], initial_bump<1>(cell));
                      });
    }
}
