// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// A rank sees every interface that touches one of its cells, whatever the levels of the cells it holds.

#include <array>
#include <cstddef>

#include <gtest/gtest.h>

#include <samurai/field.hpp>
#include <samurai/interface.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#include "mpi_test_utils.hpp"

namespace
{
    class InterfaceLevels : public samurai_test::MpiTest
    {
      public:

        using Mesh = samurai::MRMesh<samurai::mesh_config<1>>;

        /// A cell of the level `coarse` on the first rank, followed by two cells of the next level on the last one.
        static Mesh make_mesh(std::size_t coarse)
        {
            const boost::mpi::communicator world;
            typename Mesh::cl_type cl;
            if (world.rank() == 0)
            {
                cl[coarse][{}].add_interval({0, 1});
            }
            if (world.rank() == world.size() - 1)
            {
                cl[coarse + 1][{}].add_interval({2, 4});
            }
            return samurai::mra::make_mesh(cl, samurai::mesh_config<1>().min_level(coarse).max_level(coarse + 1));
        }

        /// The level jump and the interface between the two fine cells, for the ranks that hold one of their cells.
        static std::size_t expected_interfaces()
        {
            const boost::mpi::communicator world;
            if (world.rank() == world.size() - 1)
            {
                return 2;
            }
            return world.rank() == 0 ? 1 : 0;
        }
    };

    TEST_F(InterfaceLevels, traversal_of_the_mesh)
    {
        for (const std::size_t coarse : {std::size_t{0}, std::size_t{1}})
        {
            const auto mesh   = make_mesh(coarse);
            std::size_t count = 0;
            samurai::for_each_interior_interface(mesh,
                                                 [&](const auto&, const auto&)
                                                 {
                                                     ++count;
                                                 });
            EXPECT_EQ(count, expected_interfaces()) << "coarse level " << coarse;
        }
    }

    TEST_F(InterfaceLevels, coefficients_of_the_flux_schemes)
    {
        for (const std::size_t coarse : {std::size_t{0}, std::size_t{1}})
        {
            auto mesh = make_mesh(coarse);
            auto u    = samurai::make_scalar_field<double>("u", mesh);
            u.fill(1.);

            const auto count = [&](const auto& scheme)
            {
                std::size_t n = 0;
                scheme.for_each_interior_interface_and_coeffs(u,
                                                              [&](const auto&...)
                                                              {
                                                                  ++n;
                                                              });
                return n;
            };
            EXPECT_EQ(count(samurai::make_diffusion_order2<decltype(u)>()), expected_interfaces()) << "linear, coarse level " << coarse;
            EXPECT_EQ(count(samurai::make_convection_upwind<decltype(u)>()), expected_interfaces()) << "nonlinear, coarse level " << coarse;
        }
    }
}
