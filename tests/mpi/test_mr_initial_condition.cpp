// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The adaptation of a multiresolution mesh to an initial condition (Adapt::adapt_to_initial_condition)
// in a build with MPI: it runs on one process and throws on several.

#include <cmath>
#include <functional>
#include <stdexcept>

#include <gtest/gtest.h>

#include <boost/mpi.hpp>

#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace
{
    class mr_initial_condition : public samurai_test::MpiTest
    {
    };

    TEST_F(mr_initial_condition, one_process_only)
    {
        constexpr std::size_t dim = 2;
        auto config     = samurai::mesh_config<dim>().min_level(2).max_level(7).start_level(2).periodic(true).disable_args_parse();
        auto mesh       = samurai::mra::make_mesh(samurai::Box<double, dim>({0., 0.}, {1., 1.}), config);
        auto u          = samurai::make_scalar_field<double>("u", mesh);
        auto mra_config = samurai::mra_config().epsilon(1e-3);
        auto f          = [](const auto& x)
        {
            return std::exp(-50. * ((x[0] - 0.4) * (x[0] - 0.4) + (x[1] - 0.45) * (x[1] - 0.45)));
        };

        boost::mpi::communicator world;
        if (world.size() > 1)
        {
            // Every process throws, before any communication: none waits for another.
            bool throws = false;
            try
            {
                samurai::make_MRAdapt(u).adapt_to_initial_condition(mra_config, f);
            }
            catch (const std::runtime_error&)
            {
                throws = true;
            }
            EXPECT_TRUE(boost::mpi::all_reduce(world, throws, std::logical_and<>()));
        }
        else
        {
            samurai::make_MRAdapt(u).adapt_to_initial_condition(mra_config, f);
            EXPECT_GT(mesh.nb_cells(), 0);
        }
    }
}
