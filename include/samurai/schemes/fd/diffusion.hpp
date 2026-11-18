// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>
#include <utility>

#include "../../stencil.hpp"
#include "point_scheme.hpp"

namespace samurai::fd
{
    /**
     * @brief Second-order centred Laplacian on the (2 dim + 1)-point star.
     *
     * The stencil reaches one point on each side in every direction, so the
     * scheme's interior excludes every boundary point.
     */
    template <std::size_t dim>
    auto make_laplacian()
    {
        const auto stencil                    = star_stencil<dim, 1>();
        static constexpr std::size_t n_points = 1 + 2 * dim;

        std::size_t centre = 0;
        for (std::size_t k = 0; k < n_points; ++k)
        {
            bool is_centre = true;
            for (std::size_t d = 0; d < dim; ++d)
            {
                is_centre = is_centre && stencil(k, d) == 0;
            }
            if (is_centre)
            {
                centre = k;
            }
        }

        return make_point_scheme("laplacian",
                                 stencil,
                                 [centre](auto& out, const auto& u, double h)
                                 {
                                     [&]<std::size_t... k>(std::index_sequence<k...>)
                                     {
                                         out = ((u[k] + ...) - static_cast<double>(n_points) * u[centre]) / (h * h);
                                     }(std::make_index_sequence<n_points>{});
                                 });
    }

} // namespace samurai::fd
