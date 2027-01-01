// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <gtest/gtest.h>
#include <xtensor/containers/xarray.hpp>
#include <xtensor/containers/xfixed.hpp>

#include <samurai/cell.hpp>
#include <samurai/interval.hpp>

namespace samurai
{
    TEST(cell, length)
    {
        auto indices          = xt::xtensor_fixed<int, xt::xshape<2>>({1, 1});
        double scaling_factor = 1;
        Cell<2, Interval<int>> c{
            {0, 0},
            scaling_factor,
            1,
            indices,
            0
        };
        EXPECT_EQ(c.length, 0.5);
    }

    TEST(cell, center)
    {
        auto indices          = xt::xtensor_fixed<int, xt::xshape<2>>({1, 1});
        double scaling_factor = 1;
        Cell<2, Interval<int>> c{
            {0, 0},
            scaling_factor,
            1,
            indices,
            0
        };
        xt::xarray<double> expected{.75, .75};
        EXPECT_EQ(c.center(), expected);
    }

    TEST(cell, first_corner)
    {
        auto indices          = xt::xtensor_fixed<int, xt::xshape<2>>({1, 1});
        double scaling_factor = 1;
        Cell<2, Interval<int>> c{
            {0, 0},
            scaling_factor,
            1,
            indices,
            0
        };
        xt::xarray<double> expected{.5, .5};
        EXPECT_EQ(c.corner(), expected);
    }
}
