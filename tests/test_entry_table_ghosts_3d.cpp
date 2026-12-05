// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// test_entry_table_ghosts.cpp in 3D, apart to keep each file light to compile.

#include <gtest/gtest.h>

#include "entry_table_ghost_test_utils.hpp"

namespace samurai
{
    TEST(entry_table, outer_ghosts_same_with_and_without_tables_3d)
    {
        test::check_outer_ghost_entries<3>();
        test::check_outer_ghost_entries<3>(true);
    }

    TEST(entry_table, ghosts_same_as_field_operators_3d)
    {
        test::check_ghost_entries<3>(false);
        test::check_ghost_entries<3>(true);
    }
}
