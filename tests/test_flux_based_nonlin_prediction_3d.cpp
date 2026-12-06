// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The 3D part of test_flux_based_nonlin_prediction.cpp, compiled apart to bound the memory a
// translation unit needs.

#include <gtest/gtest.h>

#include "flux_based_nonlin_prediction.hpp"

namespace samurai
{
    TEST(flux_based_nonlin_predicted_stencil_3d, matches_portion)
    {
        check_all_predicted_stencil_values<3>();
    }
}
