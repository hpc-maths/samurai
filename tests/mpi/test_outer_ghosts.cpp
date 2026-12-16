// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The ghosts outside the domain that two ranks exchange, on a domain that is not a box. A mesh built
// from a cell list under MPI has the union of the subdomains as its domain, which can have a slit
// or parts that touch along a diagonal only. The ghosts outside the domain beyond such a gap must
// not be the cells on its other side: the exchange would then write a ghost value into a cell of
// the neighbour.

#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <boost/mpi.hpp>
#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace mpi = boost::mpi;

namespace samurai
{
    namespace
    {
        constexpr std::size_t dim   = 2;
        constexpr std::size_t level = 4;
        using mesh_t                = MRMesh<mesh_config<dim>>;
        using mesh_id_t             = mesh_t::mesh_id_t;

        class outer_ghosts : public samurai_test::MpiTest
        {
        };

        // A value per cell that differs from cell to cell
        template <class Cell>
        double cell_value(const Cell& cell)
        {
            return 100. + (cell.indices[0] * 7 + cell.indices[1] * 3) % 11;
        }

        using key_t = std::tuple<std::size_t, int, int>; // level, i, j

        // The values of the ghosts outside the domain that this rank holds, after a ghost update
        template <class Field>
        std::map<key_t, double> out_of_domain_ghost_values(const Field& u)
        {
            const auto& mesh = u.mesh();
            std::map<key_t, double> values;
            for (std::size_t l = 0; l <= mesh.max_level(); ++l)
            {
                std::map<key_t, bool> outside;
                difference(mesh[mesh_id_t::reference][l], mesh.domain(l))(
                    [&](const auto& i, const auto& index)
                    {
                        for (auto x = i.start; x < i.end; ++x)
                        {
                            outside[{l, x, index[0]}] = true;
                        }
                    });
                for_each_cell(mesh[mesh_id_t::reference][l],
                              [&](const auto& cell)
                              {
                                  const key_t key{l, cell.indices[0], cell.indices[1]};
                                  if (outside.contains(key))
                                  {
                                      values[key] = u[cell];
                                  }
                              });
            }
            return values;
        }

        // Every ghost outside the domain that several ranks hold and fill has the same value on all of
        // them: the result of a ghost update does not depend on the partition.
        bool same_out_of_domain_ghosts_on_every_rank(const std::map<key_t, double>& values)
        {
            mpi::communicator world;
            std::vector<double> local;
            for (const auto& [key, value] : values)
            {
                local.push_back(static_cast<double>(std::get<0>(key)));
                local.push_back(static_cast<double>(std::get<1>(key)));
                local.push_back(static_cast<double>(std::get<2>(key)));
                local.push_back(value);
            }
            std::vector<std::vector<double>> all;
            mpi::all_gather(world, local, all);

            std::map<key_t, std::pair<double, int>> first; // value and rank of the first rank that fills it
            bool same = true;
            for (int r = 0; r < static_cast<int>(all.size()); ++r)
            {
                for (std::size_t k = 0; k < all[static_cast<std::size_t>(r)].size(); k += 4)
                {
                    const auto& v = all[static_cast<std::size_t>(r)];
                    const key_t key{static_cast<std::size_t>(v[k]), static_cast<int>(v[k + 1]), static_cast<int>(v[k + 2])};
                    const double value = v[k + 3];
                    if (std::isnan(value))
                    {
                        continue;
                    }
                    auto [it, inserted] = first.try_emplace(key, value, r);
                    if (!inserted && it->second.first != value)
                    {
                        if (world.rank() == 0)
                        {
                            std::cerr << "ghost (level " << std::get<0>(key) << ", " << std::get<1>(key) << ", " << std::get<2>(key)
                                      << ") holds " << it->second.first << " on rank " << it->second.second << " and " << value
                                      << " on rank " << r << std::endl;
                        }
                        same = false;
                    }
                }
            }
            return same;
        }

        // The cells [0, 16) x [0, 16) at `level` without the hole [lo, hi) x [lo, hi), rank 0 holding the
        // rows below `cut` and rank 1 the others.
        mesh_t::cl_type domain_with_a_hole(int lo, int hi, int cut)
        {
            mpi::communicator world;
            mesh_t::cl_type cl;
            const int y_begin = world.rank() == 0 ? 0 : cut;
            const int y_end   = world.rank() == 0 ? cut : 16;
            for (int y = y_begin; y < y_end; ++y)
            {
                if (y >= lo && y < hi)
                {
                    cl[level][{y}].add_interval({0, lo});
                    cl[level][{y}].add_interval({hi, 16});
                }
                else
                {
                    cl[level][{y}].add_interval({0, 16});
                }
            }
            return cl;
        }

        // The ghosts outside the domain that the ranks exchange hold no cell of the domain, and a
        // ghost update leaves the values of the cells of every rank as they are.
        void exchanges_keep_the_cells(const mesh_t::cl_type& cl)
        {
            mpi::communicator world;
            auto config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).disable_args_parse();
            auto mesh   = mra::make_mesh(cl, config);
            ASSERT_GE(mesh.ghost_width(), 2);

            auto u = make_scalar_field<double>("u", mesh);

            bool no_cell_of_the_domain = true;
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                no_cell_of_the_domain = no_cell_of_the_domain
                                     && intersection(out_of_domain_ghosts_sent_to(level, mesh, neighbour), mesh.domain(level)).empty()
                                     && intersection(out_of_domain_ghosts_received_from(level, mesh, neighbour), mesh.domain(level)).empty();
            }
            EXPECT_TRUE_ALL_RANKS(no_cell_of_the_domain);

            u.fill(0);
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = cell_value(cell);
                          });
            make_bc<Dirichlet<1>>(u, 0.);
            update_ghost_mr(u);

            bool cells_kept = true;
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              if (u[cell] != cell_value(cell))
                              {
                                  std::cerr << "[rank " << world.rank() << "] cell (" << cell.indices[0] << ", " << cell.indices[1]
                                            << ") holds " << u[cell] << " instead of " << cell_value(cell) << std::endl;
                                  cells_kept = false;
                              }
                          });
            EXPECT_TRUE_ALL_RANKS(cells_kept);
        }
    }

    // A slit one cell wide between the subdomains of two ranks: the layers of ghosts outside the
    // domain beyond the slit are not the cells on its other side.
    TEST_F(outer_ghosts, a_slit_in_the_domain_keeps_the_cells_across_it)
    {
        mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "two subdomains, one on each side of the slit";
        }

        // rank 0 holds x < 8, rank 1 holds x > 8, and the column x = 8 is out of the domain for
        // y >= 2 (rank 0 holds its two first cells, which join the two sides)
        mesh_t::cl_type cl;
        for (int y = 0; y < 16; ++y)
        {
            if (world.rank() == 0)
            {
                cl[level][{y}].add_interval({0, y < 2 ? 9 : 8});
            }
            else
            {
                cl[level][{y}].add_interval({9, 16});
            }
        }
        exchanges_keep_the_cells(cl);
    }

    // Two squares of the domain one cell apart along the diagonal, one on each rank: the ghosts
    // beyond the corner of one square are not the cells of the other.
    TEST_F(outer_ghosts, a_diagonal_gap_in_the_domain_keeps_the_cells_across_it)
    {
        mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "two subdomains, one on each side of the gap";
        }

        // rank 0 holds [0, 8) x [0, 8), rank 1 holds [9, 16) x [9, 16)
        mesh_t::cl_type cl;
        const int lo = world.rank() == 0 ? 0 : 9;
        const int hi = world.rank() == 0 ? 8 : 16;
        for (int y = lo; y < hi; ++y)
        {
            cl[level][{y}].add_interval({lo, hi});
        }
        exchanges_keep_the_cells(cl);
    }

    // A ghost in the corner of a hole lies beyond two faces of the domain: the B.C. of each face fills
    // it, and the B.C. applied last gives its value. When the partition gives the two boundary cells
    // to two ranks, both ranks must still end with that value.
    TEST_F(outer_ghosts, a_hole_corner_between_two_ranks_has_one_value)
    {
        mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "the partition cuts the hole at the row of its corner";
        }

        // hole [4, 12)^2; rank 0 holds the rows y < 4, so the boundary cell (3, 4) left of the corner
        // ghost (4, 4) is on rank 1 and the boundary cell (4, 3) below it on rank 0
        auto config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).disable_args_parse();
        auto mesh   = mra::make_mesh(domain_with_a_hole(4, 12, 4), config);

        auto u = make_scalar_field<double>("u", mesh);
        u.fill(std::numeric_limits<double>::quiet_NaN());
        for_each_cell(mesh[mesh_id_t::cells],
                      [&](const auto& cell)
                      {
                          u[cell] = cell_value(cell);
                      });
        make_bc<Dirichlet<1>>(u, 0.);
        update_ghost_mr(u);

        const auto values = out_of_domain_ghost_values(u);
        EXPECT_TRUE_ALL_RANKS(same_out_of_domain_ghosts_on_every_rank(values));

        // The B.C. in +y comes after the B.C. in +x: the corner ghost is the mirror of the cell below it
        const key_t corner{level, 4, 4};
        const double expected = -(100. + (4 * 7 + 3 * 3) % 11);
        const bool corner_ok  = !values.contains(corner) || values.at(corner) == expected;
        if (!corner_ok)
        {
            std::cerr << "[rank " << world.rank() << "] corner ghost (4, 4) holds " << values.at(corner) << " instead of " << expected
                      << std::endl;
        }
        EXPECT_TRUE_ALL_RANKS(corner_ok);
    }

    // The same with three layers of B.C. ghosts and coarser levels below the cells: the ghosts of the
    // hole within three cells of two faces, and their projections below the min level, have one value.
    TEST_F(outer_ghosts, a_hole_corner_band_between_two_ranks_has_one_value_at_every_level)
    {
        mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "the partition cuts the hole within three rows of its corner";
        }

        auto config = mesh_config<dim>().min_level(level - 1).max_level(level).max_stencil_radius(3).disable_args_parse();
        auto mesh   = mra::make_mesh(domain_with_a_hole(4, 12, 6), config);

        auto u = make_scalar_field<double>("u", mesh);
        u.fill(std::numeric_limits<double>::quiet_NaN());
        for_each_cell(mesh[mesh_id_t::cells],
                      [&](const auto& cell)
                      {
                          u[cell] = cell_value(cell);
                      });
        make_bc<Dirichlet<3>>(u, 0.);
        update_ghost_mr(u);

        EXPECT_TRUE_ALL_RANKS(same_out_of_domain_ghosts_on_every_rank(out_of_domain_ghost_values(u)));
    }

    // for_each_owned_outer_ghosts without the ghosts each direction gives, the signature of v0.36.0,
    // computes them itself and finds the same ghosts as with them.
    TEST_F(outer_ghosts, owned_outer_ghosts_without_the_given_ghosts_are_the_same)
    {
        mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "the partition cuts the hole two rows above its bottom face";
        }

        auto config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).disable_args_parse();
        auto mesh   = mra::make_mesh(domain_with_a_hole(4, 12, 6), config);

        auto collect = [](auto&& for_each)
        {
            mesh_t::lcl_type lcl(level);
            for_each(
                [&](auto&& owned_ghosts)
                {
                    owned_ghosts(
                        [&](const auto& i, const auto& index)
                        {
                            lcl[index].add_interval(i);
                        });
                });
            return mesh_t::lca_type(lcl);
        };

        const auto given = outer_layers_given(mesh, level);
        const auto& held = mesh[mesh_id_t::reference][level];
        const auto with  = collect(
            [&](auto&& f)
            {
                for_each_owned_outer_ghosts(mesh, level, given, mesh.subdomain(level), held, f);
            });
        const auto without = collect(
            [&](auto&& f)
            {
                for_each_owned_outer_ghosts(mesh, level, mesh.subdomain(level), held, f);
            });
        EXPECT_TRUE_ALL_RANKS(!with.empty());
        EXPECT_TRUE_ALL_RANKS(with == without);
    }

    // The B.C. ghosts of an axis that the field does not have are not exchanged: asking for them is an
    // error, not an exchange of whatever the plan holds past its last axis.
    TEST_F(outer_ghosts, directional_bc_ghosts_of_an_axis_beyond_the_dimension_are_refused)
    {
        DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        domain.remove({0.25, 0.25}, {0.75, 0.75});
        auto config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).scaling_factor(1.).disable_args_parse();
        auto mesh   = mra::make_mesh(domain, config);
        auto u      = make_scalar_field<double>("u", mesh, 0.);

        EXPECT_NO_THROW(update_directional_bc_ghosts(u, dim - 1));
        EXPECT_THROW(update_directional_bc_ghosts(u, dim), std::invalid_argument);
        EXPECT_THROW(directional_bc_ghosts(3), std::invalid_argument);
    }
}
