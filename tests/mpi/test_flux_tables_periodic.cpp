// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The flux tables in periodic directions with MPI neighbours: the interfaces with a neighbour through the periodic boundary,
// at the same level and at level jumps, receive their fluxes as in the legacy traversal, bit for bit on every rank.

#include <array>
#include <cstddef>
#include <type_traits>

#include <gtest/gtest.h>

#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#include "../flux_table_test_utils.hpp"

namespace samurai
{
    using namespace test;

    namespace
    {
        template <std::size_t dim, std::size_t S>
        void expect_periodic_same_as_legacy(const std::array<bool, dim>& periodic, std::size_t min_level, std::size_t max_level)
        {
            with_periodic_ball_mesh<dim>(periodic,
                                         min_level,
                                         max_level,
                                         S / 2,
                                         [&](auto& mesh)
                                         {
                                             using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                                             auto input  = make_input<Field>(mesh, 0.31);

                                             auto legacy         = make_test_scheme<Field, S>();
                                             const auto expected = evaluate(legacy, input);

                                             auto tables = make_test_scheme<Field, S>();
                                             tables.use_flux_tables();
                                             expect_same_as_legacy(evaluate(tables, input), expected);
                                             for (std::size_t d = 0; d < dim; ++d)
                                             {
                                                 EXPECT_TRUE(tables.flux_tables_report(d).used) << "direction " << d;
                                             }
                                         });
        }
    }

    TEST(flux_tables_mpi, periodic_same_as_legacy_2d)
    {
        expect_periodic_same_as_legacy<2, 2>({true, true}, 5, 5);
        expect_periodic_same_as_legacy<2, 2>({true, true}, 2, 7);
        expect_periodic_same_as_legacy<2, 2>({true, false}, 2, 7);
        expect_periodic_same_as_legacy<2, 4>({true, true}, 2, 7);
    }

    TEST(flux_tables_mpi, periodic_same_as_legacy_3d)
    {
        expect_periodic_same_as_legacy<3, 2>({true, true, true}, 2, 4);
    }
}
