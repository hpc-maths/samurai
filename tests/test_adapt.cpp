// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/algorithm/update.hpp>
#include <samurai/amr/mesh.hpp>
#include <samurai/bc.hpp>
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

    // Fills the ghosts of a constant field with homogeneous Neumann conditions, and checks that they hold the
    // constant: all those inside the domain and, outside, those next to a face with a boundary condition.
    // The corner ghosts that no scheme reads may be left unfilled.
    template <class Field>
    void expect_ghosts_of_a_constant(Field& u)
    {
        static constexpr std::size_t dim = Field::dim;
        auto& mesh                       = u.mesh();
        using mesh_id_t                  = typename std::decay_t<decltype(mesh)>::mesh_id_t;

        u.resize();
        u.fill(std::nan(""));
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = 2.;
                      });
        update_ghost_mr(u);

        for (std::size_t level = mesh[mesh_id_t::cells].min_level(); level <= mesh.max_level(); ++level)
        {
            std::size_t nb_wrong = 0;
            auto check           = [&](auto&& ghosts)
            {
                for_each_cell(mesh,
                              ghosts,
                              [&](const auto& cell)
                              {
                                  nb_wrong += std::abs(u[cell] - 2.) < 1e-12 ? 0 : 1; // NaN is wrong too
                              });
            };
            const auto& ghosts = mesh[mesh_id_t::cells_and_ghosts][level];
            const auto& domain = mesh.domain(level);
            check(intersection(ghosts, domain));
            for_each_cartesian_direction<dim>(
                [&](auto d, const auto& direction)
                {
                    if (!mesh.is_periodic(d))
                    {
                        check(difference(intersection(ghosts, translate(mesh[mesh_id_t::cells][level], direction)), domain));
                        // next to the ghosts that are projected from finer cells
                        check(difference(intersection(mesh[mesh_id_t::reference][level],
                                                      translate(intersection(mesh.get_union()[level], domain), direction)),
                                         domain));
                    }
                });
            EXPECT_EQ(nb_wrong, 0) << "ghosts of level " << level;
        }
    }

    // A domain which is not a set of whole cells at the coarse levels: the adaptation creates no cell
    // that overruns it. When it is periodic, the ghosts of the adapted mesh hold the right values: near
    // the periodic faces, no cell is at a level where the period is not a whole number of cells.
    //
    // The field varies in the middle of the domain only, so that nothing else keeps fine cells at its faces.
    TYPED_TEST(adapt_test, domain_that_is_not_a_set_of_whole_coarse_cells)
    {
        static constexpr std::size_t dim = TypeParam::value;
        constexpr std::size_t min_level  = 1;
        constexpr std::size_t max_level  = 5;

        // The first level where the domain is a set of whole cells goes from min_level to max_level.
        for (const double length : {4., 4.25, 4.125, 4.0625, 4.96875})
        {
            for (const bool periodic : {false, true})
            {
                SCOPED_TRACE("length " + std::to_string(length) + ", periodic " + std::to_string(periodic));
                xt::xtensor_fixed<double, xt::xshape<dim>> min_corner;
                xt::xtensor_fixed<double, xt::xshape<dim>> max_corner;
                min_corner.fill(0.);
                max_corner.fill(1.);
                max_corner[0] = length;

                auto config = mesh_config<dim>().min_level(min_level).max_level(max_level).periodic(periodic).scaling_factor(1.).disable_args_parse();
                auto mesh = mra::make_mesh(Box<double, dim>(min_corner, max_corner), config);
                auto u    = make_scalar_field<double>("u", mesh);
                if (!periodic)
                {
                    make_bc<Neumann<1>>(u, 0.);
                }
                auto adapt = make_MRAdapt(u);
                for (std::size_t k = 0; k < 2; ++k)
                {
                    u.resize();
                    for_each_cell(mesh,
                                  [&](const auto& cell)
                                  {
                                      const double x = cell.center(0) - 0.5 * length;
                                      u[cell]        = std::exp(-300. * x * x);
                                  });
                    adapt(samurai::mra_config().epsilon(1e-3));
                }

                using mesh_id_t = typename decltype(mesh)::mesh_id_t;
                double volume   = 0.;
                bool inside     = true;
                for_each_cell(mesh,
                              [&](const auto& cell)
                              {
                                  volume += std::pow(cell.length, dim);
                                  inside = inside && cell.corner(0) >= 0. && cell.corner(0) + cell.length <= length;
                              });
                EXPECT_EQ(test::global_min(static_cast<int>(inside)), 1);
                EXPECT_DOUBLE_EQ(test::global_sum(volume), length);
                EXPECT_GT(test::global_sum(mesh[mesh_id_t::cells][min_level + 1].nb_cells()), 0); // the interior is coarse

                expect_ghosts_of_a_constant(u);
                if (periodic)
                {
                    // the averages of a sine wave on the cells: the ghosts are third order accurate
                    const double k     = 2. * M_PI / length;
                    const auto average = [k](const auto& cell)
                    {
                        const double x = cell.corner(0);
                        return (std::cos(k * x) - std::cos(k * (x + cell.length))) / (k * cell.length);
                    };
                    u.resize();
                    u.fill(std::nan(""));
                    for_each_cell(mesh,
                                  [&](const auto& cell)
                                  {
                                      u[cell] = average(cell);
                                  });
                    update_ghost_mr(u);
                    bool accurate = true;
                    for (std::size_t level = min_level; level <= max_level; ++level)
                    {
                        if (test::global_sum(mesh[mesh_id_t::cells][level].nb_cells()) == 0)
                        {
                            continue;
                        }
                        for_each_cell(mesh[mesh_id_t::cells_and_ghosts][level],
                                      [&](const auto& cell)
                                      {
                                          // false for NaN too
                                          accurate = accurate
                                                  && std::abs(u[cell] - average(cell)) < 20. * std::pow(2. * cell.length / length, 3);
                                      });
                    }
                    EXPECT_EQ(test::global_min(static_cast<int>(accurate)), 1);
                }
            }
        }
    }

    // The same on a domain built from cells, with incomplete parents at every level along its faces, around a
    // hole and inside a corner, whatever the directions that are periodic.
    TYPED_TEST(adapt_test, domain_from_cells_that_is_not_a_set_of_whole_coarse_cells)
    {
        static constexpr std::size_t dim = TypeParam::value;
        using mesh_t                     = MRMesh<mesh_config<dim>>;
        using mesh_id_t                  = typename mesh_t::mesh_id_t;
        constexpr std::size_t min_level  = 1;
        constexpr std::size_t max_level  = dim == 3 ? 4 : 5;
        const std::array<int, 3> nb_cells{133, dim == 3 ? 21 : 75, 19};

        for (const bool hole : {false, true})
        {
            for (std::size_t nb_periodic = 0; nb_periodic <= dim; ++nb_periodic) // the first directions
            {
                SCOPED_TRACE("hole " + std::to_string(hole) + ", periodic directions " + std::to_string(nb_periodic));
                typename mesh_t::cl_type cells;
                auto add_row = [&](const xt::xtensor_fixed<int, xt::xshape<dim - 1>>& yz)
                {
                    bool in_hole = hole;
                    bool in_cut  = hole && nb_periodic == 0;
                    for (std::size_t d = 1; d < dim; ++d)
                    {
                        in_hole = in_hole && yz[d - 1] >= 7 && yz[d - 1] < 12;
                        in_cut  = in_cut && yz[d - 1] >= 15;
                    }
                    const int end = in_cut ? 99 : nb_cells[0];
                    if (in_hole)
                    {
                        cells[max_level][yz].add_interval({0, 45});
                        cells[max_level][yz].add_interval({62, end});
                    }
                    else
                    {
                        cells[max_level][yz].add_interval({0, end});
                    }
                };
                xt::xtensor_fixed<int, xt::xshape<dim - 1>> yz;
                if constexpr (dim == 1)
                {
                    add_row(yz);
                }
                else
                {
                    for (yz[0] = 0; yz[0] < nb_cells[1]; ++yz[0])
                    {
                        if constexpr (dim == 2)
                        {
                            add_row(yz);
                        }
                        else
                        {
                            for (yz[1] = 0; yz[1] < nb_cells[2]; ++yz[1])
                            {
                                add_row(yz);
                            }
                        }
                    }
                }

                std::array<bool, dim> periodic{};
                std::fill_n(periodic.begin(), nb_periodic, true);
                auto config = mesh_config<dim>().min_level(min_level).max_level(max_level).periodic(periodic).scaling_factor(1.).disable_args_parse();
                auto mesh           = mra::make_mesh(cells, config);
                const auto expected = mesh.nb_cells(mesh_id_t::cells);
                auto u              = make_scalar_field<double>("u", mesh);
                if (nb_periodic < dim)
                {
                    make_bc<Neumann<1>>(u, 0.);
                }
                auto adapt = make_MRAdapt(u);
                for (std::size_t k = 0; k < 2; ++k)
                {
                    u.resize();
                    for_each_cell(mesh,
                                  [&](const auto& cell)
                                  {
                                      const double x = cell.center(0) - 20. / (1 << max_level);
                                      u[cell]        = std::exp(-300. * x * x);
                                  });
                    adapt(samurai::mra_config().epsilon(1e-3));
                }
                EXPECT_LT(mesh.nb_cells(mesh_id_t::cells), expected);

                // as many finest cells as the domain, and none outside: the cells are those of the domain
                std::size_t volume = 0;
                for (std::size_t level = min_level; level <= max_level; ++level)
                {
                    const auto& level_cells = mesh[mesh_id_t::cells][level];
                    volume += level_cells.nb_cells() << (dim * (max_level - level));
                    EXPECT_TRUE(difference(self(level_cells).on(max_level), mesh.domain()).empty()) << "level " << level;
                }
                EXPECT_EQ(volume, mesh.domain().nb_cells());

                expect_ghosts_of_a_constant(u);

                if (!hole && nb_periodic > 0)
                {
                    // The ghosts through the wrap of x, away from the other faces, hold the averages of a sine
                    // wave at the third order.
                    const double length = static_cast<double>(nb_cells[0]) / (1 << max_level);
                    const double k      = 2. * M_PI / length;
                    const auto average  = [k](const auto& cell)
                    {
                        const double x = cell.corner(0);
                        return (std::cos(k * x) - std::cos(k * (x + cell.length))) / (k * cell.length);
                    };
                    for_each_cell(mesh,
                                  [&](const auto& cell)
                                  {
                                      u[cell] = average(cell);
                                  });
                    update_ghost_mr(u);
                    std::size_t nb_checked = 0;
                    std::size_t nb_wrong   = 0;
                    for_each_cell(mesh[mesh_id_t::cells_and_ghosts],
                                  [&](const auto& cell)
                                  {
                                      bool checked = cell.center(0) < 0. || cell.center(0) > length;
                                      for (std::size_t d = 1; d < dim; ++d)
                                      {
                                          const double extent = static_cast<double>(nb_cells[d]) / (1 << max_level);
                                          checked             = checked && std::abs(cell.center(d) - 0.5 * extent) < 0.15 * extent;
                                      }
                                      if (checked)
                                      {
                                          ++nb_checked;
                                          nb_wrong += std::abs(u[cell] - average(cell)) < 20. * std::pow(2. * cell.length / length, 3) ? 0
                                                                                                                                       : 1;
                                      }
                                  });
                    EXPECT_GT(nb_checked, 0);
                    EXPECT_EQ(nb_wrong, 0);
                }
            }
        }
    }

    // An affine field with the matching Dirichlet condition, on a domain cut along x: the ghosts inside the
    // domain, those next to a cell, and those behind the cells that overrun the domain hold the exact
    // values, whatever the directions that are periodic (the field does not vary along them).
    TYPED_TEST(adapt_test, affine_field_on_a_domain_that_is_not_a_set_of_whole_coarse_cells)
    {
        static constexpr std::size_t dim = TypeParam::value;
        constexpr std::size_t min_level  = 1;
        constexpr std::size_t max_level  = 5;
        constexpr double length          = 4.0625; // whole cells from level 4 on

        for (std::size_t nb_periodic = 0; nb_periodic < dim; ++nb_periodic) // the last directions
        {
            SCOPED_TRACE("periodic directions " + std::to_string(nb_periodic));
            xt::xtensor_fixed<double, xt::xshape<dim>> min_corner;
            xt::xtensor_fixed<double, xt::xshape<dim>> max_corner;
            min_corner.fill(0.);
            max_corner.fill(1.);
            max_corner[0] = length;
            std::array<bool, dim> periodic{};
            std::fill_n(periodic.rbegin(), nb_periodic, true);

            const auto affine = [&](const auto& x)
            {
                double value = 1.;
                for (std::size_t d = 0; d < dim - nb_periodic; ++d)
                {
                    value += static_cast<double>(d + 2) * x[d];
                }
                return value;
            };

            auto config = mesh_config<dim>().min_level(min_level).max_level(max_level).periodic(periodic).scaling_factor(1.).disable_args_parse();
            auto mesh = mra::make_mesh(Box<double, dim>(min_corner, max_corner), config);
            auto u    = make_scalar_field<double>("u", mesh);
            make_bc<Dirichlet<1>>(u,
                                  [&](const auto&, const auto&, const auto& x)
                                  {
                                      return affine(x);
                                  });
            using mesh_id_t = typename decltype(mesh)::mesh_id_t;

            for (const bool adapted : {false, true})
            {
                SCOPED_TRACE(adapted ? "adapted" : "uniform");
                if (adapted)
                {
                    auto adapt = make_MRAdapt(u);
                    for (std::size_t k = 0; k < 2; ++k)
                    {
                        u.resize();
                        for_each_cell(mesh,
                                      [&](const auto& cell)
                                      {
                                          const double x = cell.center(0) - 0.5 * length;
                                          u[cell]        = affine(cell.center()) + std::exp(-300. * x * x);
                                      });
                        adapt(samurai::mra_config().epsilon(1e-3));
                    }
                }
                u.resize();
                u.fill(std::nan(""));
                for_each_cell(mesh,
                              [&](const auto& cell)
                              {
                                  u[cell] = affine(cell.center());
                              });
                update_ghost_mr(u);

                std::size_t nb_behind = 0;
                for (std::size_t level = min_level; level <= max_level; ++level)
                {
                    std::size_t nb_wrong = 0;
                    const auto check     = [&](const auto& cell)
                    {
                        nb_wrong += std::abs(u[cell] - affine(cell.center())) < 1e-11 ? 0 : 1; // NaN is wrong too
                    };
                    const auto& domain = mesh.domain(level);
                    auto inside        = intersection(mesh[mesh_id_t::cells_and_ghosts][level], domain);
                    for_each_cell(mesh, inside, check);
                    for_each_cartesian_direction<dim>(
                        [&](auto d, const auto& direction)
                        {
                            if (!mesh.is_periodic(d))
                            {
                                auto next_to_a_cell = difference(
                                    intersection(mesh[mesh_id_t::reference][level], translate(mesh[mesh_id_t::cells][level], direction)),
                                    domain);
                                for_each_cell(mesh, next_to_a_cell, check);
                            }
                        });
                    EXPECT_EQ(nb_wrong, 0) << "level " << level;

                    // the first ghost that lies entirely beyond the end of the domain
                    const auto behind = static_cast<int>(std::ceil(length * (1 << level)));
                    for_each_cell(mesh[mesh_id_t::reference][level],
                                  [&](const auto& cell)
                                  {
                                      bool checked = level < 4 && cell.indices[0] == behind;
                                      for (std::size_t d = 1; d < dim; ++d)
                                      {
                                          checked = checked && cell.center(d) > 0. && cell.center(d) < 1.;
                                      }
                                      if (checked)
                                      {
                                          ++nb_behind;
                                          check(cell);
                                      }
                                  });
                    EXPECT_EQ(nb_wrong, 0) << "level " << level << ", behind the cells that overrun the domain";
                }
                EXPECT_GT(nb_behind, 0);
            }
        }
    }

    // The ghosts of childless_bc_ghosts are those whose entry in the table of the projection has no children.
    // Returns their number.
    template <class Mesh>
    std::size_t expect_childless_ghosts_of_the_projection(const Mesh& mesh)
    {
        static constexpr std::size_t dim = Mesh::dim;
        using index_set                  = std::set<std::size_t>;
        using mesh_id_t                  = typename Mesh::mesh_id_t;

        std::size_t nb_childless = 0;
        for (std::size_t level = 0; level < mesh.max_level(); ++level)
        {
            for_each_cartesian_direction<dim>(
                [&](const auto& direction)
                {
                    for (std::size_t layer = 1; layer <= detail::outer_half_ghost_width(mesh); ++layer)
                    {
                        index_set expected;
                        const auto projection = detail::bc_projection_table<dim>()(level, direction, layer);
                        for (const auto& entry : detail::record_entries(mesh, projection).entries)
                        {
                            if (entry.children.count == 0)
                            {
                                expected.insert(entry.cell);
                            }
                        }
                        const auto ghosts = detail::childless_bc_ghosts(mesh, level, direction, layer);
                        auto selected     = intersection(mesh[mesh_id_t::reference][level], ghosts);
                        index_set childless;
                        for_each_cell(mesh,
                                      selected,
                                      [&](const auto& cell)
                                      {
                                          childless.insert(static_cast<std::size_t>(cell.index));
                                      });
                        EXPECT_EQ(childless, expected) << "level " << level << ", direction " << direction << ", layer " << layer;
                        nb_childless += expected.size();
                    }
                });
        }
        return nb_childless;
    }

    // Calls f on the ghosts of `level` whose first index is `x` and that face the unit square (segment) in the
    // other directions.
    template <class Mesh, class Func>
    void for_each_ghost_behind_the_cut(const Mesh& mesh, std::size_t level, int x, Func&& f)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;
        for_each_cell(mesh[mesh_id_t::reference][level],
                      [&](const auto& cell)
                      {
                          bool behind = cell.indices[0] == x;
                          for (std::size_t d = 1; d < Mesh::dim; ++d)
                          {
                              behind = behind && cell.center(d) > 0. && cell.center(d) < 1.;
                          }
                          if (behind)
                          {
                              f(cell);
                          }
                      });
    }

    // Each layer that the projection of the B.C. fills behind a cell that the domain cuts, on its own. The
    // domain ends in the middle of the cell 32 of level 3, and the cells of level 3 go up to it, so that the
    // mesh holds the further layers of ghosts of level 3. Those behind the last fine ghost are extrapolated:
    // the second layer for a ghost width of 3, from a cell of the domain and the first layer, and the third
    // one for a ghost width of 5, from the first two layers.
    TYPED_TEST(adapt_test, every_projected_layer_behind_a_cut_cell)
    {
        static constexpr std::size_t dim = TypeParam::value;
        using mesh_t                     = MRMesh<mesh_config<dim>>;
        using mesh_id_t                  = typename mesh_t::mesh_id_t;
        constexpr std::size_t level      = 3;

        const auto affine = [](const auto& x)
        {
            double value = 1.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                value += static_cast<double>(d + 2) * x[d];
            }
            return value;
        };
        DirectionVector<dim> direction;
        direction.fill(0);
        direction[0] = 1;

        for (const int ghost_width : {3, 5})
        {
            SCOPED_TRACE("ghost width " + std::to_string(ghost_width));
            typename mesh_t::cl_type cells;
            const auto add_rows = [&](std::size_t l, int start, int end)
            {
                const int n = dim > 1 ? 1 << l : 1;
                xt::xtensor_fixed<int, xt::xshape<dim - 1>> yz;
                for (int row = 0; row < (dim > 2 ? n * n : n); ++row)
                {
                    int rest = row;
                    for (std::size_t d = 0; d + 1 < dim; ++d)
                    {
                        yz[d] = rest % n;
                        rest /= n;
                    }
                    cells[l][yz].add_interval({start, end});
                }
            };
            add_rows(level, 0, 32);
            add_rows(level + 1, 64, 65);
            auto config = mesh_config<dim>()
                              .min_level(level)
                              .max_level(level + 1)
                              .max_stencil_radius(ghost_width)
                              .scaling_factor(1.)
                              .disable_args_parse();
            auto mesh = mra::make_mesh(cells, config);
            ASSERT_EQ(mesh.ghost_width(), ghost_width);
            const std::size_t nb_layers = detail::outer_half_ghost_width(mesh);
            ASSERT_EQ(nb_layers, ghost_width == 3 ? 2 : 3);

            // the right values everywhere, except in the layers to fill
            auto u = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh[mesh_id_t::reference],
                          [&](const auto& cell)
                          {
                              u[cell] = affine(cell.center());
                          });
            for (std::size_t layer = 1; layer <= nb_layers; ++layer)
            {
                for_each_ghost_behind_the_cut(mesh,
                                              level,
                                              32 + static_cast<int>(layer),
                                              [&](const auto& cell)
                                              {
                                                  u[cell] = std::nan("");
                                              });
            }
            for (std::size_t layer = 1; layer <= nb_layers; ++layer)
            {
                project_bc(level, direction, static_cast<int>(layer), u);
                std::size_t nb_ghosts = 0;
                std::size_t nb_wrong  = 0;
                for_each_ghost_behind_the_cut(mesh,
                                              level,
                                              32 + static_cast<int>(layer),
                                              [&](const auto& cell)
                                              {
                                                  ++nb_ghosts;
                                                  nb_wrong += std::abs(u[cell] - affine(cell.center())) < 1e-11 ? 0 : 1; // NaN is wrong too
                                              });
                EXPECT_GT(nb_ghosts, 0) << "layer " << layer;
                EXPECT_EQ(nb_wrong, 0) << "layer " << layer;

                const auto nb_extrapolated = [&](auto&& table)
                {
                    return detail::record_entries(mesh, table(level, direction, layer)).entries.size();
                };
                EXPECT_EQ(nb_extrapolated(detail::incomplete_cell_extrapolation_table<dim, 3>()), layer == nb_layers ? nb_ghosts : 0);
                EXPECT_EQ(nb_extrapolated(detail::incomplete_cell_extrapolation_table<dim, 2>()), 0);
            }
            EXPECT_GT(expect_childless_ghosts_of_the_projection(mesh), 0);
        }
    }

    // A domain thinner than a cell of level 2 along x: there is no second cell to extrapolate the ghost behind
    // it from, which gets a copy of the only one.
    TYPED_TEST(adapt_test, copy_behind_a_cut_cell_of_a_domain_one_cell_thick)
    {
        static constexpr std::size_t dim = TypeParam::value;
        constexpr std::size_t level      = 2;

        xt::xtensor_fixed<double, xt::xshape<dim>> min_corner;
        xt::xtensor_fixed<double, xt::xshape<dim>> max_corner;
        min_corner.fill(0.);
        max_corner.fill(1.);
        max_corner[0] = 0.125;

        auto config = mesh_config<dim>().min_level(1).max_level(4).scaling_factor(1.).disable_args_parse();
        auto mesh   = mra::make_mesh(Box<double, dim>(min_corner, max_corner), config);
        auto u      = make_scalar_field<double>("u", mesh);

        const auto affine = [](const auto& x)
        {
            return 1. + 2. * x[0];
        };
        make_bc<Dirichlet<1>>(u,
                              [&](const auto&, const auto&, const auto& x)
                              {
                                  return affine(x);
                              });
        u.fill(std::nan(""));
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = affine(cell.center());
                      });
        update_ghost_mr(u);

        // the cell of level 2 has the value of the field at its center, 1 / 8
        std::size_t nb_ghosts = 0;
        std::size_t nb_wrong  = 0;
        for_each_ghost_behind_the_cut(mesh,
                                      level,
                                      1,
                                      [&](const auto& cell)
                                      {
                                          ++nb_ghosts;
                                          nb_wrong += std::abs(u[cell] - 1.25) < 1e-12 ? 0 : 1; // NaN is wrong too
                                      });
        EXPECT_GT(nb_ghosts, 0);
        EXPECT_EQ(nb_wrong, 0);

        DirectionVector<dim> direction;
        direction.fill(0);
        direction[0]       = 1;
        const auto copies  = detail::incomplete_cell_extrapolation_table<dim, 2>()(level, direction, std::size_t{1});
        const auto linears = detail::incomplete_cell_extrapolation_table<dim, 3>()(level, direction, std::size_t{1});
        EXPECT_EQ(detail::record_entries(mesh, copies).entries.size(), nb_ghosts);
        EXPECT_EQ(detail::record_entries(mesh, linears).entries.size(), 0);
        EXPECT_GT(expect_childless_ghosts_of_the_projection(mesh), 0);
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
}
