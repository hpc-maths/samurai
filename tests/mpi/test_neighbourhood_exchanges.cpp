// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The exchanges restricted to the neighbourhood: the boxes the ranks decide from, and the
// meshes they send each other.

#include <array>
#include <utility>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/mpi/collectives.hpp>
#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace mpi = boost::mpi;

namespace samurai
{
    namespace
    {
        constexpr std::size_t dim = 2;
        using mesh_t              = MRMesh<mesh_config<dim>>;

        class neighbourhood_exchanges : public samurai_test::MpiTest
        {
          protected:

            static mesh_t make_mesh(std::size_t min_level, std::size_t max_level)
            {
                auto config = mesh_config<dim>().min_level(min_level).max_level(max_level).disable_args_parse();
                return mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
            }
        };
    }

    // Every rank holds the boxes of the subdomains of its neighbours that the neighbours hold of
    // themselves: the decision to exchange is the same on both sides.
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

        EXPECT_EQ(mesh.subdomain_boxes().size(), mesh_t::ca_type::max_size + 1);
        for (const auto& neighbour : mesh.mpi_neighbourhood())
        {
            const auto& theirs = all_flat[static_cast<std::size_t>(neighbour.rank)];
            ASSERT_EQ(neighbour.boxes.size() * 6, theirs.size());
            for (std::size_t level = 0; level < neighbour.boxes.size(); ++level)
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    EXPECT_EQ(neighbour.boxes[level].lo[k], theirs[6 * level + k]);
                    EXPECT_EQ(neighbour.boxes[level].hi[k], theirs[6 * level + 3 + k]);
                }
            }
            // the neighbour reaches the same decision from its own boxes and the copy it holds of mine
            LevelBoundingBoxes their_own(neighbour.boxes.size());
            for (std::size_t level = 0; level < their_own.size(); ++level)
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    their_own[level].lo[k] = theirs[6 * level + k];
                    their_own[level].hi[k] = theirs[6 * level + 3 + k];
                }
            }
            for (std::size_t level = 0; level < neighbour.boxes.size(); ++level)
            {
                for (const long long margin : {1LL, 3LL, 10LL, 100LL})
                {
                    EXPECT_EQ(mesh.is_near(neighbour, level, margin), are_near<dim>(their_own, mesh.subdomain_boxes(), level, margin));
                }
            }
        }
    }

    // The boxes follow the mesh through a swap, as the neighbourhood does.
    TEST_F(neighbourhood_exchanges, boxes_follow_the_swap)
    {
        auto a                 = make_mesh(3, 5);
        auto b                 = make_mesh(3, 5);
        const auto boxes_of_a  = a.subdomain_boxes();
        const auto count_of_a  = a.mpi_neighbourhood().size();
        auto cells             = a[mesh_t::mesh_id_t::cells];
        auto other             = mra::make_mesh(cells, mesh_config<dim>().min_level(3).max_level(5).disable_args_parse());
        const auto boxes_other = other.subdomain_boxes();

        a.swap(other);
        EXPECT_EQ(a.mpi_neighbourhood().size(), count_of_a);
        ASSERT_EQ(a.subdomain_boxes().size(), boxes_of_a.size());
        for (std::size_t level = 0; level < boxes_of_a.size(); ++level)
        {
            EXPECT_EQ(a.subdomain_boxes()[level].lo, boxes_other[level].lo);
            EXPECT_EQ(a.subdomain_boxes()[level].hi, boxes_other[level].hi);
            EXPECT_EQ(other.subdomain_boxes()[level].lo, boxes_of_a[level].lo);
            EXPECT_EQ(other.subdomain_boxes()[level].hi, boxes_of_a[level].hi);
        }
    }

    namespace
    {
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
    }

    // A mesh adapted from a reference mesh whose subdomains did not change keeps its neighbourhood
    TEST_F(neighbourhood_exchanges, neighbourhood_kept_when_the_subdomains_do_not_change)
    {
        auto config      = mesh_config<dim>().min_level(3).max_level(5).disable_args_parse();
        auto ref         = make_mesh(3, 5);
        const auto cells = ref[mesh_t::mesh_id_t::cells];

        const mesh_t kept(cells, ref);
        const auto fresh = mra::make_mesh(cells, config);

        EXPECT_EQ(neighbourhood_summary(kept), neighbourhood_summary(ref));
        EXPECT_EQ(neighbourhood_summary(kept), neighbourhood_summary(fresh));
        EXPECT_TRUE(kept == ref);
    }

    // Cells that moved to another rank: the neighbourhood is found again, as a mesh built from them would
    TEST_F(neighbourhood_exchanges, neighbourhood_found_again_when_a_subdomain_changes)
    {
        mpi::communicator world;
        auto config = mesh_config<dim>().min_level(3).max_level(5).disable_args_parse();
        auto ref    = make_mesh(3, 5);

        // every rank takes the cells of the next one
        using ca_t = mesh_t::ca_type;
        ca_t moved;
        const auto next   = (world.rank() + 1) % world.size();
        const auto prev   = (world.rank() + world.size() - 1) % world.size();
        mpi::request send = world.isend(prev, 0, ref[mesh_t::mesh_id_t::cells]);
        world.recv(next, 0, moved);
        send.wait();

        const mesh_t rediscovered(moved, ref);
        const auto fresh = mra::make_mesh(moved, config);

        EXPECT_EQ(neighbourhood_summary(rediscovered), neighbourhood_summary(fresh));
        EXPECT_TRUE(rediscovered == fresh);
    }

    namespace
    {
        template <class A, class B>
        bool same_cells(const A& a, const B& b)
        {
            return difference(a, b).empty() && difference(b, a).empty();
        }
    }

    // A rank holds, of the mesh of a neighbour, the cells within the margin of its own subdomain, at
    // the levels where the subdomains are less than twice the margin apart.
    TEST_F(neighbourhood_exchanges, a_neighbour_is_known_by_the_cells_near_this_rank)
    {
        using mesh_id_t = mesh_t::mesh_id_t;
        using ca_t      = mesh_t::ca_type;
        mpi::communicator world;

        // wide enough for a rank to hold cells further than the margin from its neighbour
        auto mesh = make_mesh(3, 8);
        ASSERT_TRUE(mesh.restricts_exchanges());

        std::array<std::vector<ca_t>, 3> everyone;
        const std::array ids{mesh_id_t::cells, mesh_id_t::cells_and_ghosts, mesh_id_t::reference};
        for (std::size_t k = 0; k < ids.size(); ++k)
        {
            mpi::all_gather(world, mesh[ids[k]], everyone[k]);
        }

        const auto margin  = mesh.neighbourhood_margin();
        bool cut_something = false;
        for (const auto& neighbour : mesh.mpi_neighbourhood())
        {
            for (std::size_t k = 0; k < ids.size(); ++k)
            {
                const auto& theirs = everyone[k][static_cast<std::size_t>(neighbour.rank)];
                for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                {
                    // what the neighbour sent: the cells of its level within the margin of this rank, when near
                    // (the neighbour decides from the same two boxes)
                    mesh_t::lca_type sent(level);
                    if (!theirs[level].empty() && are_near<dim>(neighbour.boxes, mesh.subdomain_boxes(), level, 2 * margin))
                    {
                        sent = clip(theirs[level], mesh.subdomain_boxes()[level], margin);
                    }
                    EXPECT_TRUE(same_cells(neighbour.mesh[ids[k]][level], sent)) << "level " << level << " of array " << k;
                    cut_something = cut_something || sent.nb_cells() < theirs[level].nb_cells();
                }
            }
        }
        // the test is not empty: some rank cut something
        EXPECT_TRUE(mpi::all_reduce(world, cut_something, std::logical_or<bool>()));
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

        using ca_t = mesh_t::ca_type;
        ca_t received;
        mpi::request send = world.isend((world.rank() + 1) % world.size(), 0, mesh[mesh_t::mesh_id_t::reference]);
        world.recv((world.rank() + world.size() - 1) % world.size(), 0, received);
        send.wait();

        // the same cells as the mesh of the previous rank has, which is what it sent
        std::vector<ca_t> everyone;
        mpi::all_gather(world, mesh[mesh_t::mesh_id_t::reference], everyone);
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
}
