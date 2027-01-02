// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <gtest/gtest.h>

#include <samurai/cell_list.hpp>

namespace samurai
{
    TEST(cell_list, constructor)
    {
        constexpr size_t dim = 2;

        CellList<dim> cell_list;
    }
}
