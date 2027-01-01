// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The ghosts outside the domain that two ranks exchange, on a domain that is not a box. A mesh built
// from a cell list under MPI has the union of the subdomains as its domain, which can have a slit
// or parts that touch along a diagonal only. The ghosts outside the domain beyond such a gap must
// not be the cells on its other side: the exchange would then write a ghost value into a cell of
// the neighbour.

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/serialization/vector.hpp>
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
            int hash = 0;
            for (std::size_t d = 0; d < cell.indices.size(); ++d)
            {
                hash += cell.indices[d] * (7 - 4 * static_cast<int>(d));
            }
            return 100. + ((hash % 11) + 11) % 11;
        }

        using key_t                         = std::array<int, 4>; // level, i, j, k (0 in 2D)
        constexpr std::size_t key_and_value = 5;

        template <class Cell>
        key_t key_of(const Cell& cell)
        {
            key_t key{static_cast<int>(cell.level), 0, 0, 0};
            for (std::size_t d = 0; d < cell.indices.size(); ++d)
            {
                key[d + 1] = static_cast<int>(cell.indices[d]);
            }
            return key;
        }

        std::string describe(const key_t& key)
        {
            return "(level " + std::to_string(key[0]) + ", " + std::to_string(key[1]) + ", " + std::to_string(key[2]) + ", "
                 + std::to_string(key[3]) + ")";
        }

        // The values of the ghosts outside the domain that this rank holds, after a ghost update
        template <class Field>
        std::map<key_t, double> out_of_domain_ghost_values(const Field& u)
        {
            using field_mesh_t = std::decay_t<decltype(u.mesh())>;
            using lca_t        = typename field_mesh_t::lca_type;
            using id_t         = typename field_mesh_t::mesh_id_t;

            const auto& mesh = u.mesh();
            std::map<key_t, double> values;
            for (std::size_t l = 0; l <= mesh.max_level(); ++l)
            {
                const lca_t outside(difference(mesh[id_t::reference][l], mesh.domain(l)));
                std::set<key_t> outside_keys;
                for_each_cell(outside,
                              [&](const auto& cell)
                              {
                                  outside_keys.insert(key_of(cell));
                              });
                for_each_cell(mesh[id_t::reference][l],
                              [&](const auto& cell)
                              {
                                  const auto key = key_of(cell);
                                  if (outside_keys.contains(key))
                                  {
                                      values[key] = u[cell];
                                  }
                              });
            }
            return values;
        }

        // The ghosts outside the domain of `values`, as a flat vector of their keys and values
        std::vector<double> flatten(const std::map<key_t, double>& values)
        {
            std::vector<double> flat;
            for (const auto& [key, value] : values)
            {
                flat.insert(flat.end(), key.begin(), key.end());
                flat.push_back(value);
            }
            return flat;
        }

        std::map<key_t, double> unflatten(const std::vector<double>& flat)
        {
            std::map<key_t, double> values;
            for (std::size_t k = 0; k < flat.size(); k += key_and_value)
            {
                const key_t key{static_cast<int>(flat[k]),
                                static_cast<int>(flat[k + 1]),
                                static_cast<int>(flat[k + 2]),
                                static_cast<int>(flat[k + 3])};
                values[key] = flat[k + 4];
            }
            return values;
        }

        // The ghosts outside the domain of a run with every cell on rank 0, the sequential result, given
        // on every rank: the ghosts of `values` of rank 0 when `values` come from such a run.
        std::map<key_t, double> oracle_on_every_rank(const std::map<key_t, double>& values)
        {
            mpi::communicator world;
            std::vector<double> flat = flatten(values);
            mpi::broadcast(world, flat, 0);
            return unflatten(flat);
        }

        // The ghost update of each rank gives the ghosts outside the domain of the sequential run
        // `oracle`: none is NaN, every ghost a rank holds is one of the oracle with its value, and every
        // ghost of the oracle is held by a rank. A ghost that no rank fills stays NaN and fails, and a
        // ghost that two ranks fill differently differs from the oracle on one of them.
        bool same_as_oracle(const std::map<key_t, double>& values, const std::map<key_t, double>& oracle)
        {
            mpi::communicator world;
            bool same = true;
            for (const auto& [key, expected] : oracle)
            {
                if (std::isnan(expected))
                {
                    std::cerr << "ghost " << describe(key) << " is not filled by the sequential run" << std::endl;
                    same = false;
                }
            }
            for (const auto& [key, value] : values)
            {
                const auto found = oracle.find(key);
                if (found == oracle.end())
                {
                    std::cerr << "[rank " << world.rank() << "] ghost " << describe(key) << " is not a ghost of the sequential run"
                              << std::endl;
                    same = false;
                }
                else if (!(value == found->second))
                {
                    std::cerr << "[rank " << world.rank() << "] ghost " << describe(key) << " holds " << value << " instead of "
                              << found->second << std::endl;
                    same = false;
                }
            }

            std::vector<std::vector<double>> all;
            mpi::all_gather(world, flatten(values), all);
            std::map<key_t, double> held;
            for (const auto& flat : all)
            {
                held.merge(unflatten(flat));
            }
            for (const auto& [key, expected] : oracle)
            {
                if (!held.contains(key))
                {
                    std::cerr << "ghost " << describe(key) << " of the sequential run is held by no rank" << std::endl;
                    same = false;
                }
            }
            return same;
        }

        int all_on_rank_0(int, int)
        {
            return 0;
        }

        // An arbitrary owner of the cell (i, j) of level 3 on any number of ranks, as a load balancing
        // could leave them: blocks of 2 x 2 cells scattered over the ranks.
        int scattered(int i, int j)
        {
            return ((i / 2) * 5 + (j / 2) * 3) % mpi::communicator().size();
        }

        // The cells [0, 16) x [0, 16) at `level` without the hole [lo, hi) x [lo, hi), rank 0 holding the
        // rows below `cut` and rank 1 the others: with `cut` = 16, every cell is on rank 0.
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

        // The ghosts outside the domain that each rank holds after a ghost update of the cells `cl`: the
        // cells hold cell_value, the ghosts NaN before the update, and the B.C. is a Dirichlet of
        // `bc_layers` layers.
        // The ranks exchange the same cells, not only as many (see detail::check_exchange_plan_cells).
        template <std::size_t bc_layers, class CellList, class Config>
        std::map<key_t, double> ghosts_after_update(const CellList& cl, const Config& config)
        {
            auto mesh = mra::make_mesh(cl, config);
            EXPECT_TRUE_ALL_RANKS(detail::check_exchange_plan_cells(mesh).empty());
            auto u = make_scalar_field<double>("u", mesh);
            u.fill(std::numeric_limits<double>::quiet_NaN());
            using id_t = typename decltype(mesh)::mesh_id_t;
            for_each_cell(mesh[id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = cell_value(cell);
                          });
            make_bc<Dirichlet<bc_layers>>(u, 0.);
            update_ghost_mr(u);
            return out_of_domain_ghost_values(u);
        }

        // The square [0, 24)^2 of level 3 without the hole [8, 16)^2, refined from level 3 to level 7
        // around the cells (10, 7) to (15, 7) of level 3 below the hole: a cell of level l is split
        // when it lies within two cells of level l of them, so that the mesh is graded and these cells
        // are split into cells of level 7 only. Every cell is on the rank owner(i, j) of the cell (i, j)
        // of level 3 that holds it.
        template <class Owner>
        mesh_t::cl_type hole_with_a_deeply_refined_face(Owner owner)
        {
            mpi::communicator world;
            constexpr std::size_t coarsest = 3;
            constexpr std::size_t finest   = 7;
            mesh_t::cl_type cl;
            const auto in_domain = [](int i, int j)
            {
                return i >= 0 && i < 24 && j >= 0 && j < 24 && !(i >= 8 && i < 16 && j >= 8 && j < 16);
            };
            // whether the cell (i, j) of `l` lies within two cells of level l of the refined cells
            const auto near_refined = [](std::size_t l, int i, int j)
            {
                const int scale = 1 << (l - coarsest);
                const int lo_i  = 10 * scale - 2;
                const int hi_i  = 16 * scale + 1;
                const int lo_j  = 7 * scale - 2;
                const int hi_j  = 8 * scale + 1;
                return i >= lo_i && i <= hi_i && j >= lo_j && j <= hi_j;
            };
            std::function<void(std::size_t, int, int, int)> add = [&](std::size_t l, int i, int j, int owner)
            {
                if (l < finest && near_refined(l, i, j))
                {
                    for (int dj = 0; dj < 2; ++dj)
                    {
                        for (int di = 0; di < 2; ++di)
                        {
                            add(l + 1, 2 * i + di, 2 * j + dj, owner);
                        }
                    }
                }
                else if (owner == world.rank())
                {
                    cl[l][{j}].add_interval({i, i + 1});
                }
            };
            for (int j = 0; j < 24; ++j)
            {
                for (int i = 0; i < 24; ++i)
                {
                    if (in_domain(i, j))
                    {
                        add(coarsest, i, j, owner(i, j));
                    }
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
        auto config       = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).disable_args_parse();
        const auto oracle = oracle_on_every_rank(ghosts_after_update<1>(domain_with_a_hole(4, 12, 16), config));
        const auto values = ghosts_after_update<1>(domain_with_a_hole(4, 12, 4), config);
        EXPECT_TRUE_ALL_RANKS(same_as_oracle(values, oracle));

        // The B.C. in +y comes after the B.C. in +x: the corner ghost is the mirror of the cell below it,
        // and both ranks hold it
        const key_t corner{static_cast<int>(level), 4, 4, 0};
        const double expected = -(100. + (4 * 7 + 3 * 3) % 11);
        EXPECT_EQ(oracle.at(corner), expected);
        EXPECT_TRUE_ALL_RANKS(values.contains(corner));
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

        auto config       = mesh_config<dim>().min_level(level - 1).max_level(level).max_stencil_radius(3).disable_args_parse();
        const auto oracle = oracle_on_every_rank(ghosts_after_update<3>(domain_with_a_hole(4, 12, 16), config));
        EXPECT_TRUE_ALL_RANKS(same_as_oracle(ghosts_after_update<3>(domain_with_a_hole(4, 12, 6), config), oracle));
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

        const auto delegated = outer_layers_delegated(mesh, level);
        const auto& held     = mesh[mesh_id_t::reference][level];
        const auto with      = collect(
            [&](auto&& f)
            {
                for_each_owned_outer_ghosts(mesh, level, delegated, mesh.subdomain(level), held, f);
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

        // the selections refuse the axis before they read the neighbour
        const typename decltype(mesh)::mpi_subdomain_t neighbour(0);
        EXPECT_THROW(directional_bc_ghosts_sent_to(level, dim, mesh, neighbour), std::invalid_argument);
        EXPECT_THROW(directional_bc_ghosts_received_from(level, dim, mesh, neighbour), std::invalid_argument);
    }

    // A box built from its cells is not flagged a box: no ghost lies beyond several of its faces, and
    // the ranks exchange the same cells as on the flagged box.
    TEST_F(outer_ghosts, a_box_built_from_its_cells_has_the_plan_of_a_box)
    {
        for (const bool periodic : {false, true})
        {
            auto config = mesh_config<dim>().min_level(level - 2).max_level(level).max_stencil_radius(2).disable_args_parse();
            config.periodic({periodic, false});
            const auto box  = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
            const auto mesh = mra::make_mesh(box[mesh_id_t::cells], config);

            EXPECT_TRUE_ALL_RANKS(!mesh.domain().is_box());
            EXPECT_TRUE_ALL_RANKS(!mesh.has_direction_overlaps());
            EXPECT_TRUE_ALL_RANKS(mesh.exchange_plan() == box.exchange_plan());
        }
    }

    // The ranks far from a re-entrant corner know that there is one: every rank takes part in the
    // exchange of the directional B.C. ghosts.
    TEST_F(outer_ghosts, every_rank_knows_the_overlaps_of_the_directions)
    {
        DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        domain.remove({0.25, 0.25}, {0.75, 0.75});
        auto config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).scaling_factor(1.).disable_args_parse();
        const auto mesh = mra::make_mesh(domain, config);
        EXPECT_TRUE_ALL_RANKS(mesh.has_direction_overlaps());
    }

    // for_each_owned_outer_ghosts takes any cells: each ghost of the overlaps of the directions has a
    // single owner, at the level of the cells, where the ranks hold some of these ghosts, and at a
    // finer level, where none of them holds any.
    TEST_F(outer_ghosts, a_ghost_that_no_rank_holds_has_a_single_owner)
    {
        // the square [0, 16)^2 without the hole [4, 12)^2, cut into bands of rows
        mpi::communicator world;
        mesh_t::cl_type cl;
        for (int y = 16 * world.rank() / world.size(); y < 16 * (world.rank() + 1) / world.size(); ++y)
        {
            if (y < 4 || y >= 12)
            {
                cl[level][{y}].add_interval({0, 16});
            }
            else
            {
                cl[level][{y}].add_interval({0, 4});
                cl[level][{y}].add_interval({12, 16});
            }
        }
        const auto config = mesh_config<dim>().min_level(level).max_level(level + 2).max_stencil_radius(2).disable_args_parse();
        const auto mesh   = mra::make_mesh(mesh_t::ca_type(cl, false), config);

        for (const std::size_t l : {level, level + 2})
        {
            mesh_t::lcl_type overlaps_lcl(l);
            for_each_cartesian_direction<dim>(
                [&](const auto& direction)
                {
                    for_each_interval(mesh.direction_overlap(l, direction),
                                      [&](std::size_t, const auto& i, const auto& index)
                                      {
                                          overlaps_lcl[index].add_interval(i);
                                      });
                });
            const mesh_t::lca_type overlaps(overlaps_lcl);
            EXPECT_TRUE_ALL_RANKS(!overlaps.empty());

            const bool held_by_this_rank = !intersection(mesh[mesh_id_t::reference][l], overlaps).empty();
            EXPECT_TRUE_ALL_RANKS(l == level || !held_by_this_rank);

            // the subdomains cover the domain: the ghosts of all the owners are those of the domain
            std::map<std::pair<int, int>, int> nb_owners;
            for_each_owned_outer_ghosts(mesh,
                                        l,
                                        mesh.domain(l),
                                        overlaps,
                                        [&](auto&& owned_ghosts)
                                        {
                                            owned_ghosts(
                                                [&](const auto& i, const auto& index)
                                                {
                                                    for (int x = i.start; x < i.end; ++x)
                                                    {
                                                        ++nb_owners[{x, index[0]}];
                                                    }
                                                });
                                        });
            EXPECT_TRUE_ALL_RANKS(nb_owners.size() == overlaps.nb_cells());
            EXPECT_TRUE_ALL_RANKS(std::all_of(nb_owners.begin(),
                                              nb_owners.end(),
                                              [](const auto& ghost)
                                              {
                                                  return ghost.second == 1;
                                              }));
        }
    }

    // The ghosts a direction delegates to another one are asked for a cartesian direction only.
    TEST_F(outer_ghosts, the_ghosts_delegated_by_a_direction_that_is_not_cartesian_are_refused)
    {
        DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        domain.remove({0.25, 0.25}, {0.75, 0.75});
        auto config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).scaling_factor(1.).disable_args_parse();
        auto mesh   = mra::make_mesh(domain, config);
        const auto delegated = outer_layers_delegated(mesh, level);

        EXPECT_NO_THROW(delegated.delegated_by({0, -1}));
        EXPECT_THROW(delegated.delegated_by({0, 0}), std::invalid_argument);
        EXPECT_THROW(delegated.delegated_by({1, 1}), std::invalid_argument);
        EXPECT_THROW(delegated.delegated_by({2, 0}), std::invalid_argument);
    }

    // The cells (10, 7) to (15, 7) of level 3 below the hole are split into cells of level 7 on rank 1,
    // and the cells left of the hole are of level 3 on rank 0. The ghosts (10, 8) and (10, 9) of level
    // 3 lie in the third layer of +x beyond the cells (7, 8) and (7, 9) of rank 0, and in the first two
    // layers of +y above the cell (10, 7), which +y projects from its children: +y, after +x, gives
    // their value. Rank 0 holds them, but the copy of rank 1 that it receives keeps only the cells of
    // level 7 within the margin of its subdomain, 18 cells of level 7, and the children of (10, 7) lie
    // further. Rank 0 must still find that (10, 7) has finer cells, from the cells of level 3 and
    // below, which it knows: otherwise it takes the ghosts for +x, rank 1 for +y, and both send them.
    TEST_F(outer_ghosts, a_face_refined_beyond_the_margin_gives_its_ghosts_on_every_rank)
    {
        mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "the partition puts the cells left of the hole on rank 0, the others on rank 1";
        }

        auto config       = mesh_config<dim>().min_level(3).max_level(7).max_stencil_radius(3).disable_args_parse();
        const auto oracle = oracle_on_every_rank(ghosts_after_update<1>(hole_with_a_deeply_refined_face(all_on_rank_0), config));
        const auto values = ghosts_after_update<1>(hole_with_a_deeply_refined_face(
                                                       [](int i, int)
                                                       {
                                                           return i < 8 ? 0 : 1;
                                                       }),
                                                   config);
        EXPECT_TRUE_ALL_RANKS(same_as_oracle(values, oracle));
    }

    // The same mesh with its cells scattered over any number of ranks: the subdomains touch each other
    // at every level, and the reference of a rank must still hold the ghosts outside the domain that
    // a single process reads. Two of them were missing (#876):
    // - the ghost (21, 16) of level 4 in the hole, a prediction ghost of cells of level 5 of one rank
    //   that lies beyond the prediction radius of its subdomain, and within that of the subdomain of
    //   the rank that holds the cell below it;
    // - the children of level 2 of the ghosts of level 1, two levels below the min level, that the
    //   projection of the B.C. averages: a rank that holds such a ghost and only some of its children
    //   gave another mean.
    TEST_F(outer_ghosts, a_deeply_refined_face_scattered_over_the_ranks_gives_its_ghosts_on_every_rank)
    {
        auto config       = mesh_config<dim>().min_level(3).max_level(7).max_stencil_radius(3).disable_args_parse();
        const auto oracle = oracle_on_every_rank(ghosts_after_update<1>(hole_with_a_deeply_refined_face(all_on_rank_0), config));
        EXPECT_TRUE_ALL_RANKS(same_as_oracle(ghosts_after_update<1>(hole_with_a_deeply_refined_face(scattered), config), oracle));
    }

    // In 3D, a ghost at the corner of a cubic hole lies beyond the faces of three directions. The cube
    // [0, 12)^3 of level 3 without the hole [3, 9)^3, its cells scattered over the ranks, gives the
    // ghosts outside the domain of a run on one rank, at levels 2 and 3.
    TEST_F(outer_ghosts, a_cubic_hole_scattered_over_the_ranks_gives_its_ghosts_on_every_rank)
    {
        using mesh_3d_t = MRMesh<mesh_config<3>>;
        mpi::communicator world;
        auto make_cells = [&](auto owner)
        {
            mesh_3d_t::cl_type cl;
            for (int k = 0; k < 12; ++k)
            {
                for (int j = 0; j < 12; ++j)
                {
                    for (int i = 0; i < 12; ++i)
                    {
                        const bool in_hole = i >= 3 && i < 9 && j >= 3 && j < 9 && k >= 3 && k < 9;
                        if (!in_hole && owner(i, j, k) == world.rank())
                        {
                            cl[3][{j, k}].add_interval({i, i + 1});
                        }
                    }
                }
            }
            return cl;
        };
        auto config       = mesh_config<3>().min_level(2).max_level(3).max_stencil_radius(2).disable_args_parse();
        const auto oracle = oracle_on_every_rank(ghosts_after_update<2>(make_cells(
                                                                            [](int, int, int)
                                                                            {
                                                                                return 0;
                                                                            }),
                                                                        config));
        const auto values = ghosts_after_update<2>(make_cells(
                                                       [&](int i, int j, int k)
                                                       {
                                                           return ((i / 3) * 5 + (j / 3) * 3 + (k / 3) * 7) % world.size();
                                                       }),
                                                   config);
        EXPECT_TRUE_ALL_RANKS(same_as_oracle(values, oracle));
    }
}
