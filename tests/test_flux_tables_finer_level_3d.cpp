// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The 3D part of test_flux_tables_finer_level.cpp, compiled apart to bound the memory a translation unit needs.

#include <cstddef>
#include <type_traits>

#include <gtest/gtest.h>

#include "flux_table_test_utils.hpp"

namespace samurai
{
    using namespace test;

    TEST(flux_tables_finer_level, same_as_legacy_3d)
    {
        with_3d_mesh<3>(
            [&](auto& mesh)
            {
                ASSERT_GT(mesh.max_level(), mesh.min_level());
                expect_tables_same_as_legacy_for_every_setting<2>(mesh);
            });
    }

    // The box rows of the 3D tables, as pool_holds_the_box_rows_of_each_row in 2D: for a stencil of 2 cells and a prediction
    // radius of 1, the box has 4 coarse cells along the direction and, across it, 3 with delta_l = 1 and 5 beyond.
    TEST(flux_tables_finer_level, pool_holds_the_box_rows_of_each_row_3d)
    {
        with_3d_mesh<3>(
            [&](auto& mesh)
            {
                using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                auto scheme = make_test_scheme<Field, 2>();
                for (const int finer_level_flux : finer_level_settings)
                {
                    for (std::size_t d = 0; d < 3; ++d)
                    {
                        SCOPED_TRACE(testing::Message() << "finer_level_flux " << finer_level_flux << ", d " << d);
                        expect_exact_box_rows<1>(mesh,
                                                 scheme.flux_definition()[d].stencil,
                                                 d,
                                                 finer_level_flux,
                                                 [d](std::size_t delta_l)
                                                 {
                                                     const std::size_t across = delta_l == 1 ? 3 : 5;
                                                     return d == 0 ? across * across : 4 * across;
                                                 });
                    }
                }
            });
    }
}
