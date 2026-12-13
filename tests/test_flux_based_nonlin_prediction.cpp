// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// NonLinear flux-based schemes: the prediction of the stencil values of the fluxes at finer
// levels (--finer-level-flux). Apart from test_flux_based_nonlin.cpp, and the 3D cases in
// test_flux_based_nonlin_prediction_3d.cpp, to bound the memory a translation unit needs to
// compile.

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <tuple>

#include <gtest/gtest.h>

#include "flux_based_nonlin_prediction.hpp"

namespace samurai
{
    // The finer-level fluxes predict their stencil values with 1D matrices, one along the flux
    // direction and one across it. Their tensor product must give the prediction maps of
    // portion(), and must read the same coarse cells: no fewer (missing weights), no more (a
    // cell that may not exist, e.g. near a subdomain boundary with MPI).
    template <std::size_t radius, std::size_t dim>
    void check_prediction_matrices(std::size_t delta_l, std::size_t stencil_size, std::size_t d)
    {
        using key_t = std::array<int, dim>;

        const int n_children = 1 << delta_l;
        const auto along     = detail::prediction_matrix_1d<radius>(delta_l, -static_cast<int>(stencil_size / 2), stencil_size);
        const auto across    = detail::prediction_matrix_1d<radius>(delta_l, 0, static_cast<std::size_t>(n_children));

        // Weights read by every fine cell of the interface, per (fine cell, coarse cell).
        std::size_t n_fine = stencil_size;
        for (std::size_t k = 1; k < dim; ++k)
        {
            n_fine *= static_cast<std::size_t>(n_children);
        }
        std::map<key_t, bool> portion_cells;
        double max_error = 0;
        for (std::size_t f = 0; f < n_fine; ++f)
        {
            // fine cell: fine_row[d] along the flux direction, a child index in the others
            std::array<std::size_t, dim> fine_row;
            key_t fine;
            key_t coarse_shift;
            for (std::size_t k = 0, rest = f; k < dim; ++k)
            {
                const std::size_t n = k == d ? stencil_size : static_cast<std::size_t>(n_children);
                fine_row[k]         = rest % n;
                rest /= n;
                const int t     = (k == d ? -static_cast<int>(stencil_size / 2) : 0) + static_cast<int>(fine_row[k]);
                fine[k]         = t & (n_children - 1);
                coarse_shift[k] = t >> delta_l;
            }
            const auto& map = std::apply(
                [&](auto... i) -> const auto&
                {
                    return prediction<radius>(delta_l, i...);
                },
                fine);
            for (const auto& [offset, weight] : map.coeff)
            {
                key_t cell;
                double tensor_weight = 1;
                bool in_box          = true;
                for (std::size_t k = 0; k < dim; ++k)
                {
                    cell[k]         = offset[k] + coarse_shift[k];
                    const auto& m   = k == d ? along : across;
                    const int i_col = cell[k] - m.lo;
                    in_box          = in_box && i_col >= 0 && i_col < static_cast<int>(m.n_cols);
                    tensor_weight *= in_box ? m(fine_row[k], static_cast<std::size_t>(i_col)) : 0.;
                }
                ASSERT_TRUE(in_box) << "portion() reads a cell out of the box";
                portion_cells[cell] = true;
                max_error           = std::max(max_error, std::abs(tensor_weight - weight));
            }
        }
        EXPECT_LT(max_error, 1e-14);

        // Every cell of the box is read by portion().
        std::size_t n_box = 1;
        for (std::size_t k = 0; k < dim; ++k)
        {
            n_box *= k == d ? along.n_cols : across.n_cols;
        }
        EXPECT_EQ(portion_cells.size(), n_box);
    }

    TEST(flux_based_nonlin_prediction_matrices, tensor_product_of_portion)
    {
        for (std::size_t stencil_size : std::array<std::size_t, 3>{2, 4, 6})
        {
            for (std::size_t delta_l = 1; delta_l <= 3; ++delta_l)
            {
                check_prediction_matrices<0, 2>(delta_l, stencil_size, 0);
                check_prediction_matrices<1, 2>(delta_l, stencil_size, 0);
                check_prediction_matrices<1, 2>(delta_l, stencil_size, 1);
                check_prediction_matrices<2, 2>(delta_l, stencil_size, 1);
                check_prediction_matrices<1, 3>(delta_l, stencil_size, 0);
                check_prediction_matrices<1, 3>(delta_l, stencil_size, 2);
                check_prediction_matrices<2, 3>(delta_l, stencil_size, 1);
            }
        }
    }

    template <class T>
    class flux_based_nonlin_predicted_stencil : public ::testing::Test
    {
    };

    // 3D in test_flux_based_nonlin_prediction_3d.cpp
    using predicted_stencil_dims = ::testing::Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 2>>;
    TYPED_TEST_SUITE(flux_based_nonlin_predicted_stencil, predicted_stencil_dims, );

    TYPED_TEST(flux_based_nonlin_predicted_stencil, matches_portion)
    {
        check_all_predicted_stencil_values<TypeParam::value>();
    }
}
