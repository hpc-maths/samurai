// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

#include "../../stencil.hpp"
#include "point_scheme.hpp"

namespace samurai::fd
{
    /**
     * @brief Upwind finite differences for a . grad u, with a constant
     * velocity `a`, of order 1 or 3.
     *
     * - order 1: (u_i - u_{i-1}) / h for a > 0 (stencil radius 1);
     * - order 3: the upwind-biased (2 u_{i+1} + 3 u_i - 6 u_{i-1} + u_{i-2}) / (6 h)
     *   for a > 0 (stencil radius 2), to integrate with a Runge-Kutta method
     *   of order 3 (explicit Euler is unstable with it).
     *
     * On a point-centred mesh the scheme runs on each point's own level, so
     * its truncation error on a coarse level must stay below the details:
     * with dt proportional to h, this needs order >= 2s - 1 for a prediction
     * stencil radius s (order 3 for s = 2).
     *
     * The points whose stencil leaves the domain are not updated: the inflow
     * boundary for order 1, and also the outflow one for order 3. They carry
     * Dirichlet data (impose_dirichlet).
     */
    template <std::size_t order = 1, std::size_t dim>
    auto make_upwind(const std::array<double, dim>& a)
    {
        static_assert(order == 1 || order == 3, "upwind schemes of order 1 and 3 are available");

        // offsets of the points read in each direction, for a positive velocity
        constexpr std::array<int, order> offsets = []
        {
            if constexpr (order == 1)
            {
                return std::array<int, 1>{-1};
            }
            else
            {
                return std::array<int, 3>{1, -1, -2};
            }
        }();

        Stencil<1 + order * dim, dim> stencil;
        stencil.fill(0);
        for (std::size_t d = 0; d < dim; ++d)
        {
            const int sign = a[d] >= 0 ? 1 : -1;
            for (std::size_t k = 0; k < order; ++k)
            {
                stencil(1 + order * d + k, d) = sign * offsets[k];
            }
        }

        return make_point_scheme(order == 1 ? "upwind" : "upwind3",
                                 stencil,
                                 [a](auto& out, const auto& u, double h)
                                 {
                                     // |a_d| D(u) is a_d du/dx_d whatever the sign of a_d,
                                     // D being the derivative along the upwind direction
                                     [&]<std::size_t... d>(std::index_sequence<d...>)
                                     {
                                         if constexpr (order == 1)
                                         {
                                             out = ((std::abs(a[d]) * (u[0] - u[1 + d])) + ...) / h;
                                         }
                                         else
                                         {
                                             out = ((std::abs(a[d])
                                                     * (2. * u[1 + 3 * d] + 3. * u[0] - 6. * u[2 + 3 * d] + u[3 + 3 * d]))
                                                    + ...)
                                                 / (6. * h);
                                         }
                                     }(std::make_index_sequence<dim>{});
                                 });
    }

} // namespace samurai::fd
