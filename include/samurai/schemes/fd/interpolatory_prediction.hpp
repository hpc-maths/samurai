// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>

namespace samurai::fd
{
    /**
     * @brief Coarse points and weights that predict one odd fine point.
     *
     * The odd fine point 2k+1 lies at the coarse position k + 1/2. Its
     * predicted value is sum_m weights[m] * u(first + m), where u holds the
     * coarse point values.
     */
    template <std::size_t order>
    struct OddPointStencil
    {
        int first;
        std::array<double, order> weights;
    };

    namespace detail
    {
        // Lagrange weights at x = offset + 1/2 for the nodes 0..order-1.
        template <std::size_t order>
        constexpr std::array<double, order> lagrange_weights_at_midpoint(std::size_t offset)
        {
            const double x = static_cast<double>(offset) + 0.5;
            std::array<double, order> weights{};
            for (std::size_t m = 0; m < order; ++m)
            {
                double w = 1;
                for (std::size_t n = 0; n < order; ++n)
                {
                    if (n != m)
                    {
                        w *= (x - static_cast<double>(n)) / (static_cast<double>(m) - static_cast<double>(n));
                    }
                }
                weights[m] = w;
            }
            return weights;
        }

        // One row of weights per position of the target inside the stencil:
        // row j predicts the midpoint between nodes j and j+1.
        template <std::size_t order>
        constexpr std::array<std::array<double, order>, order - 1> midpoint_weight_table()
        {
            std::array<std::array<double, order>, order - 1> table{};
            for (std::size_t j = 0; j + 1 < order; ++j)
            {
                table[j] = lagrange_weights_at_midpoint<order>(j);
            }
            return table;
        }
    } // namespace detail

    /**
     * @brief Stencil of the interpolatory prediction of order `order` for the
     * odd fine point 2k+1, using only the coarse points lo..hi (inclusive).
     *
     * The interpolating polynomial goes through `order` consecutive coarse
     * points, so the prediction is exact for polynomials of degree below
     * `order`. Away from lo and hi the stencil is centred (k-s+1..k+s with
     * order = 2s) and the weights are the beta coefficients of the classical
     * Deslauriers-Dubuc scheme. Near lo or hi it is shifted to stay inside,
     * which keeps the same polynomial exactness without any point outside.
     */
    template <std::size_t order>
    OddPointStencil<order> odd_point_stencil(int k, int lo, int hi)
    {
        static_assert(order >= 2 && order % 2 == 0, "the interpolatory prediction order must be even and at least 2");
        static constexpr auto table = detail::midpoint_weight_table<order>();

        constexpr int half = static_cast<int>(order / 2);
        assert(hi - lo + 1 >= static_cast<int>(order) && "not enough coarse points for this prediction order");
        assert(lo <= k && k < hi);

        const int first = std::clamp(k - half + 1, lo, hi - static_cast<int>(order) + 1);
        const auto& row = table[static_cast<std::size_t>(k - first)];
        return {first, row};
    }

} // namespace samurai::fd
