// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The 3D part of test_flux_tables_finer_level.cpp, compiled apart to bound the memory a translation unit needs.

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
}
