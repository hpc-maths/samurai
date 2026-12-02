// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The exchanges restricted to the neighbourhood: the boxes the ranks decide from, and the
// meshes they send each other.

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
}
