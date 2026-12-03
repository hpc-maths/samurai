// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The exchanges restricted to the neighbourhood: the boxes the ranks decide from, the meshes they
// send each other, the plan of the ghost exchanges, and load balancing on top of them.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/mpi/collectives.hpp>
#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/tables.hpp>

#include "mpi_test_utils.hpp"

namespace mpi = boost::mpi;

namespace samurai
{
    namespace
    {
        constexpr std::size_t dim = 2;
        using mesh_t              = MRMesh<mesh_config<dim>>;
        using mesh_id_t           = mesh_t::mesh_id_t;
        using ca_t                = mesh_t::ca_type;

        class neighbourhood_exchanges : public samurai_test::MpiTest
        {
          protected:

            static mesh_t make_mesh(std::size_t min_level, std::size_t max_level)
            {
                auto config = mesh_config<dim>().min_level(min_level).max_level(max_level).disable_args_parse();
                return mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
            }
        };

        template <class A, class B>
        bool same_cells(const A& a, const B& b)
        {
            return difference(a, b).empty() && difference(b, a).empty();
        }

        // The ranks of the neighbourhood and the boxes of the neighbours of a mesh
        std::vector<long long> neighbourhood_summary(const mesh_t& mesh)
        {
            std::vector<long long> summary;
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                summary.push_back(neighbour.rank);
                for (const auto& box : neighbour.boxes)
                {
                    summary.insert(summary.end(), box.lo.begin(), box.lo.end());
                    summary.insert(summary.end(), box.hi.begin(), box.hi.end());
                }
            }
            return summary;
        }

        mesh_t refined_mesh()
        {
            return samurai_test::make_locally_refined_mesh<mesh_t>(Box<double, dim>({0., 0.}, {1., 1.}),
                                                                   5,
                                                                   [](const auto& cell)
                                                                   {
                                                                       return cell.center(0) < 0.6 && cell.center(1) < 0.4;
                                                                   });
        }

        // A value per cell that differs from cell to cell and that every value type holds exactly
        template <class Cell>
        int cell_value(const Cell& cell)
        {
            return (cell.indices[0] * 7 + cell.indices[1] * 3 + static_cast<int>(cell.level)) % 11;
        }

        // A scalar field and a field of three components of type T on a mesh, with boundary conditions
        template <class T>
        struct fields_on_a_mesh
        {
            mesh_t mesh;
            ScalarField<mesh_t, T> u;
            VectorField<mesh_t, T, 3> v;

            explicit fields_on_a_mesh(mesh_t&& m)
                : mesh(std::move(m))
                , u("u", mesh)
                , v("v", mesh)
            {
                u.fill(0);
                v.fill(0);
                for_each_cell(mesh[mesh_id_t::cells],
                              [&](const auto& cell)
                              {
                                  u[cell] = static_cast<T>(cell_value(cell));
                                  for (std::size_t c = 0; c < 3; ++c)
                                  {
                                      v[cell][c] = static_cast<T>(cell_value(cell) * static_cast<int>(c + 1));
                                  }
                              });
                make_bc<Dirichlet<1>>(u, T{0});
                make_bc<Dirichlet<1>>(v, T{0}, T{0}, T{0});
            }
        };

        // A field of tags of type T on a mesh
        template <class T>
        struct tags_on_a_mesh
        {
            mesh_t mesh;
            ScalarField<mesh_t, T> tag;

            explicit tags_on_a_mesh(mesh_t&& m)
                : mesh(std::move(m))
                , tag("tag", mesh)
            {
                tag.fill(0);
                for_each_cell(mesh[mesh_id_t::cells],
                              [&](const auto& cell)
                              {
                                  tag[cell] = static_cast<T>(1 << (cell_value(cell) % 5));
                              });
            }
        };

        // The values of a field at every cell of the reference mesh, ghosts included, as doubles
        template <class Field>
        std::vector<double> reference_values(const Field& f)
        {
            std::vector<double> values;
            for_each_cell(f.mesh()[mesh_id_t::reference],
                          [&](const auto& cell)
                          {
                              if constexpr (Field::n_comp == 1)
                              {
                                  values.push_back(static_cast<double>(f[cell]));
                              }
                              else
                              {
                                  for (std::size_t c = 0; c < Field::n_comp; ++c)
                                  {
                                      values.push_back(static_cast<double>(f[cell][c]));
                                  }
                              }
                          });
            return values;
        }

        bool close(const std::vector<double>& a, const std::vector<double>& b, double tolerance)
        {
            if (a.size() != b.size())
            {
                return false;
            }
            for (std::size_t k = 0; k < a.size(); ++k)
            {
                // the ghosts of a field filled with zeros hold NaN where nothing filled them: compare them too
                const bool both_nan = std::isnan(a[k]) && std::isnan(b[k]);
                if (!both_nan && !(std::abs(a[k] - b[k]) <= tolerance * (1. + std::abs(b[k]))))
                {
                    return false;
                }
            }
            return true;
        }
    }

    // Every rank holds the boxes of the subdomains of its neighbours that the neighbours hold of
    // themselves, and both ranks of a pair decide the same from them.
    TEST_F(neighbourhood_exchanges, neighbour_boxes_are_the_boxes_of_the_neighbours)
    {
        auto mesh = make_mesh(3, 5);
        mpi::communicator world;

        // send the boxes flat
        std::vector<long long> flat;
        for (const auto& box : mesh.subdomain_boxes())
        {
            flat.insert(flat.end(), box.lo.begin(), box.lo.end());
            flat.insert(flat.end(), box.hi.begin(), box.hi.end());
        }
        std::vector<std::vector<long long>> all_flat;
        mpi::all_gather(world, flat, all_flat);

        EXPECT_EQ(mesh.subdomain_boxes().size(), ca_t::max_size + 1);
        for (const auto& neighbour : mesh.mpi_neighbourhood())
        {
            const auto& theirs = all_flat[static_cast<std::size_t>(neighbour.rank)];
            ASSERT_EQ(neighbour.boxes.size() * 6, theirs.size());
            LevelBoundingBoxes their_own(neighbour.boxes.size());
            for (std::size_t level = 0; level < neighbour.boxes.size(); ++level)
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    EXPECT_EQ(neighbour.boxes[level].lo[k], theirs[6 * level + k]);
                    EXPECT_EQ(neighbour.boxes[level].hi[k], theirs[6 * level + 3 + k]);
                    their_own[level].lo[k] = theirs[6 * level + k];
                    their_own[level].hi[k] = theirs[6 * level + 3 + k];
                }
            }
            // the neighbour reaches the same decisions from its own boxes and the copy it holds of mine
            for (const long long margin : {1LL, 3LL, 10LL, 100LL})
            {
                const auto mine  = NeighbourhoodScope<dim>::restricted(mesh.subdomain_boxes(), margin);
                const auto other = NeighbourhoodScope<dim>::restricted(their_own, margin);
                for (std::size_t level = 0; level < neighbour.boxes.size(); ++level)
                {
                    EXPECT_EQ(mine.exchanges_with(neighbour.boxes, level), other.exchanges_with(mesh.subdomain_boxes(), level));
                    EXPECT_EQ(mine.shares_cells_with(neighbour.boxes, level), other.shares_cells_with(mesh.subdomain_boxes(), level));
                }
            }
        }
    }

    TEST_F(neighbourhood_exchanges, a_restricted_scope_needs_a_margin)
    {
        EXPECT_THROW(NeighbourhoodScope<dim>::restricted({}, 0), std::invalid_argument);
        EXPECT_FALSE(NeighbourhoodScope<dim>::full().is_restricted());
    }

    // The scope is restricted without periodicity, full with it, and the neighbour copies are cut to it
    TEST_F(neighbourhood_exchanges, the_scope_follows_the_periodicity)
    {
        auto mesh = make_mesh(3, 5);
        EXPECT_TRUE(mesh.neighbourhood_scope().is_restricted());
        EXPECT_EQ(mesh.neighbourhood_scope().margin(), mesh.neighbourhood_margin());

        auto config   = mesh_config<dim>().min_level(3).max_level(5).periodic(true).disable_args_parse();
        auto periodic = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        EXPECT_FALSE(periodic.neighbourhood_scope().is_restricted());
        EXPECT_EQ(periodic.neighbour_meshes_extent(), NeighbourMeshExtent::full);
    }

    // The boxes, the plan and what the rank holds of its neighbours follow the mesh through a swap
    TEST_F(neighbourhood_exchanges, boxes_and_plan_follow_the_swap)
    {
        auto a                 = make_mesh(3, 5);
        const auto boxes_of_a  = a.subdomain_boxes();
        const auto plan_of_a   = a.exchange_plan();
        const auto count_of_a  = a.mpi_neighbourhood().size();
        auto other             = refined_mesh();
        const auto boxes_other = other.subdomain_boxes();
        const auto plan_other  = other.exchange_plan();

        a.swap(other);
        EXPECT_EQ(other.mpi_neighbourhood().size(), count_of_a);
        ASSERT_EQ(a.subdomain_boxes().size(), boxes_of_a.size());
        for (std::size_t level = 0; level < boxes_of_a.size(); ++level)
        {
            EXPECT_EQ(a.subdomain_boxes()[level].lo, boxes_other[level].lo);
            EXPECT_EQ(a.subdomain_boxes()[level].hi, boxes_other[level].hi);
            EXPECT_EQ(other.subdomain_boxes()[level].lo, boxes_of_a[level].lo);
            EXPECT_EQ(other.subdomain_boxes()[level].hi, boxes_of_a[level].hi);
        }
        EXPECT_TRUE(a.exchange_plan() == plan_other);
        EXPECT_TRUE(other.exchange_plan() == plan_of_a);
    }

    // A mesh adapted from a reference mesh whose subdomains did not change keeps its neighbourhood,
    // and gets the plan of a mesh built from scratch
    TEST_F(neighbourhood_exchanges, neighbourhood_kept_when_the_subdomains_do_not_change)
    {
        auto config      = mesh_config<dim>().min_level(3).max_level(5).disable_args_parse();
        auto ref         = make_mesh(3, 5);
        const auto cells = ref[mesh_id_t::cells];

        const mesh_t kept(cells, ref);
        const auto fresh = mra::make_mesh(cells, config);

        EXPECT_EQ(neighbourhood_summary(kept), neighbourhood_summary(ref));
        EXPECT_EQ(neighbourhood_summary(kept), neighbourhood_summary(fresh));
        EXPECT_TRUE(kept == ref);
        EXPECT_TRUE(kept.exchange_plan() == fresh.exchange_plan());
    }

    // Cells that moved to another rank: the neighbourhood is found again, as a mesh built from them would
    TEST_F(neighbourhood_exchanges, neighbourhood_found_again_when_a_subdomain_changes)
    {
        mpi::communicator world;
        auto config = mesh_config<dim>().min_level(3).max_level(5).disable_args_parse();
        auto ref    = make_mesh(3, 5);

        // every rank takes the cells of the next one
        ca_t moved;
        const auto next   = (world.rank() + 1) % world.size();
        const auto prev   = (world.rank() + world.size() - 1) % world.size();
        mpi::request send = world.isend(prev, 0, ref[mesh_id_t::cells]);
        world.recv(next, 0, moved);
        send.wait();

        const mesh_t rediscovered(moved, ref);
        const auto fresh = mra::make_mesh(moved, config);

        EXPECT_EQ(neighbourhood_summary(rediscovered), neighbourhood_summary(fresh));
        EXPECT_TRUE(rediscovered == fresh);
        EXPECT_TRUE(rediscovered.exchange_plan() == fresh.exchange_plan());
    }

    // A rank holds, of the mesh of a neighbour, the cells within the margin of its own subdomain, at
    // the levels where the subdomains are less than twice the margin apart.
    TEST_F(neighbourhood_exchanges, a_neighbour_is_known_by_the_cells_near_this_rank)
    {
        mpi::communicator world;

        // wide enough for a rank to hold cells further than the margin from its neighbour
        auto mesh = make_mesh(3, 8);
        ASSERT_TRUE(mesh.neighbourhood_scope().is_restricted());
        EXPECT_TRUE_ALL_RANKS(mesh.mpi_neighbourhood().empty() || mesh.neighbour_meshes_extent() == NeighbourMeshExtent::halo);

        std::array<std::vector<ca_t>, 3> everyone;
        const std::array ids{mesh_id_t::cells, mesh_id_t::cells_and_ghosts, mesh_id_t::reference};
        for (std::size_t k = 0; k < ids.size(); ++k)
        {
            mpi::all_gather(world, mesh[ids[k]], everyone[k]);
        }

        bool cut_something = false;
        for (const auto& neighbour : mesh.mpi_neighbourhood())
        {
            // what the neighbour sent, decided from its own scope
            const auto theirs_scope = NeighbourhoodScope<dim>::restricted(neighbour.boxes, mesh.neighbourhood_margin());
            for (std::size_t k = 0; k < ids.size(); ++k)
            {
                const auto& theirs = everyone[k][static_cast<std::size_t>(neighbour.rank)];
                for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                {
                    mesh_t::lca_type sent(level);
                    if (!theirs[level].empty() && theirs_scope.shares_cells_with(mesh.subdomain_boxes(), level))
                    {
                        sent = theirs_scope.cut_for(theirs[level], mesh.subdomain_boxes(), level);
                    }
                    EXPECT_TRUE(same_cells(neighbour.mesh[ids[k]][level], sent)) << "level " << level << " of array " << k;
                    cut_something = cut_something || sent.nb_cells() < theirs[level].nb_cells();
                }
            }
        }
        // the test is not empty: some rank cut something
        EXPECT_TRUE(mpi::all_reduce(world, cut_something, std::logical_or<bool>()));

        // the full meshes on request
        mesh.ensure_full_neighbour_meshes();
        EXPECT_EQ(mesh.neighbour_meshes_extent(), NeighbourMeshExtent::full);
        for (const auto& neighbour : mesh.mpi_neighbourhood())
        {
            for (std::size_t k = 0; k < ids.size(); ++k)
            {
                const auto& theirs = everyone[k][static_cast<std::size_t>(neighbour.rank)];
                for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                {
                    EXPECT_TRUE(same_cells(neighbour.mesh[ids[k]][level], theirs[level])) << "level " << level << " of array " << k;
                }
            }
        }
    }

    // The cell containers are plain values for boost: no class information, no tracking, and the intervals
    // leave in one block.
    static_assert(boost::serialization::tracking_level<Interval<int, long long>>::value == boost::serialization::track_never);
    static_assert(boost::serialization::tracking_level<LevelCellArray<2>>::value == boost::serialization::track_never);
    static_assert(boost::serialization::tracking_level<CellArray<2>>::value == boost::serialization::track_never);
    static_assert(boost::serialization::implementation_level<Interval<int, long long>>::value == boost::serialization::object_serializable);
    static_assert(boost::serialization::implementation_level<LevelCellArray<2>>::value == boost::serialization::object_serializable);
    static_assert(boost::serialization::implementation_level<CellArray<2>>::value == boost::serialization::object_serializable);
    static_assert(boost::mpi::is_mpi_datatype<Interval<int, long long>>::value);

    // A cell array that goes through a message comes back the same, down to the storage indices
    TEST_F(neighbourhood_exchanges, a_cell_array_survives_a_message)
    {
        mpi::communicator world;
        auto mesh = make_mesh(3, 6);

        ca_t received;
        mpi::request send = world.isend((world.rank() + 1) % world.size(), 0, mesh[mesh_id_t::reference]);
        world.recv((world.rank() + world.size() - 1) % world.size(), 0, received);
        send.wait();

        // the same cells as the mesh of the previous rank has, which is what it sent
        std::vector<ca_t> everyone;
        mpi::all_gather(world, mesh[mesh_id_t::reference], everyone);
        const auto& expected = everyone[static_cast<std::size_t>((world.rank() + world.size() - 1) % world.size())];
        for (std::size_t level = 0; level <= ca_t::max_size; ++level)
        {
            ASSERT_TRUE(received[level] == expected[level]) << "level " << level;
            for_each_interval(received[level],
                              [&](std::size_t, const auto& interval, const auto& index)
                              {
                                  EXPECT_EQ(interval.index, expected[level].get_interval(interval, index).index);
                              });
        }
    }

    // The graduation that exchanges with the neighbours the cells near them only gives the cells of the
    // graduation that exchanges all of them: here a cascade crosses the boundary between two subdomains.
    TEST_F(neighbourhood_exchanges, graduation_restricted_to_the_neighbourhood_is_the_same)
    {
        mpi::communicator world;

        // cells of level 5, the first row of each subdomain and the last one refined down to level 8
        auto base            = make_mesh(5, 5);
        const auto first_row = base.subdomain(5).min_indices()[1];
        const auto last_row  = base.subdomain(5).max_indices()[1] - 1;
        mesh_t::cl_type cl;
        for_each_cell(base[mesh_id_t::cells],
                      [&](const auto& cell)
                      {
                          const int x = cell.indices[0];
                          const int y = cell.indices[1];
                          if ((y == first_row || y == last_row) && x >= 12 && x < 20)
                          {
                              for (int fine_y = 8 * y; fine_y < 8 * (y + 1); ++fine_y)
                              {
                                  cl[8][{fine_y}].add_interval({8 * x, 8 * (x + 1)});
                              }
                          }
                          else
                          {
                              cl[5][{y}].add_interval({x, x + 1});
                          }
                      });
        auto config     = mesh_config<dim>().min_level(5).max_level(8).disable_args_parse();
        const auto mesh = mra::make_mesh(cl, config);

        // radius 2 takes the exchange of the boundary contiguity that gives the neighbours' cells from their F
        for (const auto [width, radius] : {
                 std::pair{1U, 1},
                 std::pair{2U, 1},
                 std::pair{1U, 2},
                 std::pair{2U, 2}
        })
        {
            ca_t everything = mesh[mesh_id_t::cells];
            ca_t restricted = mesh[mesh_id_t::cells];
            make_graduation(everything, mesh.domain_pyramid(), mesh.mpi_neighbourhood(), mesh.periodicity(), width, radius);
            const auto scope = NeighbourhoodScope<dim>::restricted(mesh.subdomain_boxes(), 2 * (static_cast<long long>(width) + 1));
            make_graduation(restricted, mesh.domain_pyramid(), mesh.mpi_neighbourhood(), mesh.periodicity(), width, radius, scope);

            bool same = true;
            for (std::size_t level = 0; level <= ca_t::max_size; ++level)
            {
                same = same && same_cells(everything[level], restricted[level]);
            }
            SCOPED_TRACE("graduation width " + std::to_string(width) + ", radius " + std::to_string(radius));
            EXPECT_TRUE_ALL_RANKS(same);
            // the cascade did cross a boundary: some cells were added
            EXPECT_TRUE(mpi::all_reduce(world, everything.nb_cells() > mesh[mesh_id_t::cells].nb_cells(), std::logical_or<bool>()));
        }
    }

    // A margin that does not cover the grading of a cell is refused, on every rank, before any exchange
    TEST_F(neighbourhood_exchanges, graduation_refuses_a_margin_too_small)
    {
        const auto mesh  = make_mesh(3, 5);
        ca_t cells       = mesh[mesh_id_t::cells];
        const auto scope = NeighbourhoodScope<dim>::restricted(mesh.subdomain_boxes(), 3);
        EXPECT_THROW(make_graduation(cells, mesh.domain_pyramid(), mesh.mpi_neighbourhood(), mesh.periodicity(), 1, 1, scope),
                     std::invalid_argument);
    }

    // The plan reads the cells of the neighbours within the margin only: the full meshes give the same
    // plan, and receiving them does not change the plan of the mesh.
    TEST_F(neighbourhood_exchanges, the_plan_does_not_depend_on_the_extent_of_the_neighbour_meshes)
    {
        auto mesh             = refined_mesh();
        const auto from_halos = mesh.exchange_plan();
        EXPECT_TRUE(make_exchange_plan(mesh, mesh.neighbourhood_scope()) == from_halos);

        mesh.ensure_full_neighbour_meshes();
        EXPECT_TRUE(mesh.exchange_plan() == from_halos);
        EXPECT_TRUE_ALL_RANKS(make_exchange_plan(mesh, mesh.neighbourhood_scope()) == from_halos);
        // and the full scope on the full meshes too
        EXPECT_TRUE_ALL_RANKS(make_exchange_plan(mesh, NeighbourhoodScope<dim>::full()) == from_halos);
    }

    // What a rank holds in its cache never decides who exchanges with whom: a rank that drops its tables
    // alone takes part in the next update as the others do.
    TEST_F(neighbourhood_exchanges, one_rank_that_drops_its_tables_still_exchanges)
    {
        mpi::communicator world;
        fields_on_a_mesh<double> dropped(refined_mesh());
        fields_on_a_mesh<double> kept(refined_mesh());
        update_ghost_mr(dropped.u, dropped.v);
        update_ghost_mr(kept.u, kept.v);

        if (world.rank() == 0)
        {
            dropped.mesh.clear_entry_tables();
        }
        dropped.u.fill(0);
        kept.u.fill(0);
        for_each_cell(dropped.mesh[mesh_id_t::cells],
                      [&](const auto& cell)
                      {
                          dropped.u[cell] = 2. * cell_value(cell);
                          kept.u[cell]    = 2. * cell_value(cell);
                      });
        update_ghost_mr(dropped.u, dropped.v);
        update_ghost_mr(kept.u, kept.v);
        EXPECT_TRUE_ALL_RANKS(close(reference_values(dropped.u), reference_values(kept.u), 0.));
        EXPECT_TRUE_ALL_RANKS(close(reference_values(dropped.v), reference_values(kept.v), 0.));
    }

    namespace
    {
        // How many times the set function below was called.
        std::size_t n_builds = 0;

        auto counted_cells = stencil_table(
            [](const auto& m, std::size_t level)
            {
                using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                ++n_builds;
                return self(m[m_id_t::cells][level]);
        },
            Stencil<1, 2>{{0, 0}});
    }

    // Receiving the meshes of the neighbours again does not change the cells of the mesh: its tables stay,
    // those of the boundary conditions as any other.
    TEST_F(neighbourhood_exchanges, neighbour_updates_keep_the_tables_of_the_mesh)
    {
        fields_on_a_mesh<double> f(refined_mesh());
        update_ghost_mr(f.u, f.v); // records the tables of the ghost update and of the boundary conditions
        const auto level = f.mesh.max_level();
        n_builds         = 0;
        for_each_entry(f.mesh, counted_cells(level), [](const auto&) {});
        ASSERT_EQ(n_builds, 1u);

        const auto before = reference_values(f.u);
        f.mesh.update_neighbour_subdomain();
        f.mesh.update_meshid_neighbour(mesh_id_t::cells);
        f.mesh.ensure_full_neighbour_meshes();
        f.mesh.update_mesh_neighbour();
        for_each_entry(f.mesh, counted_cells(level), [](const auto&) {});
        EXPECT_TRUE_ALL_RANKS(n_builds == 1u);

        // the ghost update reads the same tables and gives the same values
        update_ghost_mr(f.u, f.v);
        EXPECT_TRUE_ALL_RANKS(close(reference_values(f.u), before, 0.));
    }

    // The exchanges follow the plan whatever the value type of the fields and whether the tables are on
    TEST_F(neighbourhood_exchanges, ghosts_of_every_value_type_and_without_tables)
    {
        fields_on_a_mesh<double> with_tables(refined_mesh());
        fields_on_a_mesh<double> without_tables(refined_mesh());
        fields_on_a_mesh<float> in_float(refined_mesh());

        update_ghost_mr(with_tables.u, with_tables.v);
        update_ghost_mr(in_float.u, in_float.v);
        set_entry_tables_enabled(false);
        update_ghost_mr(without_tables.u, without_tables.v);
        set_entry_tables_enabled(true);

        EXPECT_TRUE_ALL_RANKS(close(reference_values(without_tables.u), reference_values(with_tables.u), 0.));
        EXPECT_TRUE_ALL_RANKS(close(reference_values(without_tables.v), reference_values(with_tables.v), 0.));
        EXPECT_TRUE_ALL_RANKS(close(reference_values(in_float.u), reference_values(with_tables.u), 1e-6));
        EXPECT_TRUE_ALL_RANKS(close(reference_values(in_float.v), reference_values(with_tables.v), 1e-6));
    }

    // Same for the tags of the interface, assigned or merged
    TEST_F(neighbourhood_exchanges, tags_of_every_value_type)
    {
        for (const bool erase : {false, true})
        {
            tags_on_a_mesh<std::uint8_t> bytes(refined_mesh());
            tags_on_a_mesh<int> ints(refined_mesh());
            const auto before = reference_values(bytes.tag);
            for (std::size_t level = 1; level <= bytes.mesh.max_level(); ++level)
            {
                update_tag_subdomains(level, bytes.tag, erase);
                update_tag_subdomains(level, ints.tag, erase);
            }
            SCOPED_TRACE(erase ? "erase" : "merge");
            EXPECT_TRUE_ALL_RANKS(reference_values(bytes.tag) == reference_values(ints.tag));
            // something came from a neighbour
            mpi::communicator world;
            EXPECT_TRUE(mpi::all_reduce(world, reference_values(bytes.tag) != before, std::logical_or<bool>()));
        }
    }

    // Copies of the neighbours cut too close to the subdomains (a margin that does not cover the mesh):
    // the ranks find out when they check their plans, which gives the message the construction of a
    // mesh aborts with, in place of a wrong exchange or a wait for a message that does not come.
    TEST_F(neighbourhood_exchanges, a_margin_that_does_not_cover_the_mesh_is_found_out)
    {
        mpi::communicator world;
        auto mesh        = refined_mesh();
        const auto scope = mesh.neighbourhood_scope();
        EXPECT_TRUE_ALL_RANKS(detail::check_exchange_plan(mesh.exchange_plan(), mesh, scope).empty());

        const auto tiny = NeighbourhoodScope<dim>::restricted(mesh.subdomain_boxes(), 1);
        for (auto& neighbour : mesh.mpi_neighbourhood())
        {
            auto& reference = neighbour.mesh[mesh_id_t::reference];
            for (std::size_t level = 0; level <= ca_t::max_size; ++level)
            {
                reference[level] = tiny.cut_for(reference[level], mesh.subdomain_boxes(), level);
            }
        }
        const auto disagreement = detail::check_exchange_plan(make_exchange_plan(mesh, scope), mesh, scope);
        if (!disagreement.empty())
        {
            EXPECT_NE(disagreement.find("does not cover this mesh"), std::string::npos) << disagreement;
        }
        EXPECT_TRUE(mpi::all_reduce(world, !disagreement.empty(), std::logical_or<bool>()));
    }
}
