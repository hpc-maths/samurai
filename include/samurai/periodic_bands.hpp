// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>

#include <xtensor/containers/xfixed.hpp>
#include <xtensor/views/xview.hpp>

#include "box.hpp"
#include "subset/node.hpp"

namespace samurai::detail
{
    // The cells of `level` within the ghost width of the lower (min) and
    // upper (max) faces of the domain in the direction d, below the face
    // (_m) and above it (_p), and the translation from one face to the other.
    //
    // Across the other directions, the bands only span the reference cells
    // of `mesh` at `level`, not the whole domain: the domain is global and
    // grows with the number of ranks. A ghost and its image share their
    // coordinates across these directions, so for_each_pair finds every pair
    // as long as `ghosts` or `images` is the reference cells of `mesh`.
    template <class Mesh>
    struct PeriodicBands
    {
        using lca_type = typename Mesh::lca_type;
        using value_t  = typename Mesh::interval_t::value_t;

        lca_type min_m;
        lca_type max_m;
        lca_type min_p;
        lca_type max_p;
        xt::xtensor_fixed<value_t, xt::xshape<Mesh::dim>> shift;

        PeriodicBands(const Mesh& mesh, std::size_t level, std::size_t d)
        {
            using box_t               = Box<value_t, Mesh::dim>;
            constexpr std::size_t dim = Mesh::dim;

            const auto& min_indices   = mesh.domain_min_indices();
            const auto& max_indices   = mesh.domain_max_indices();
            const std::size_t delta_l = mesh.max_level() - level;
            const auto ghost_width    = mesh.ghost_width();

            xt::xtensor_fixed<value_t, xt::xshape<dim>> min_corner;
            xt::xtensor_fixed<value_t, xt::xshape<dim>> max_corner;
            for (std::size_t k = 0; k < dim; ++k)
            {
                min_corner[k] = (min_indices[k] >> delta_l) - ghost_width;
                max_corner[k] = (max_indices[k] >> delta_l) + ghost_width;
            }
            shift = mesh.periodic_shift(level, d);

            const auto& cells = mesh[Mesh::mesh_id_t::reference][level];
            if (cells.empty())
            {
                return;
            }
            const auto cells_min = cells.min_indices();
            const auto cells_max = cells.max_indices();
            for (std::size_t k = 0; k < dim; ++k)
            {
                if (k != d)
                {
                    min_corner[k] = std::max(min_corner[k], cells_min[k]);
                    max_corner[k] = std::min(max_corner[k], cells_max[k]);
                    if (min_corner[k] >= max_corner[k])
                    {
                        return;
                    }
                }
            }

            auto band = [&](value_t start)
            {
                min_corner[d] = start;
                max_corner[d] = start + ghost_width;
                return lca_type(level, box_t(min_corner, max_corner));
            };
            min_m = band((min_indices[d] >> delta_l) - ghost_width);
            max_m = band((max_indices[d] >> delta_l) - ghost_width);
            min_p = band(min_indices[d] >> delta_l);
            max_p = band(max_indices[d] >> delta_l);
        }

        // Calls f(i, index, i_image, index_image) for each interval of the
        // cells of `ghosts` outside the domain along d whose periodic image
        // is in `images`.
        template <class Ghosts, class Images, class Func>
        void for_each_pair(const Ghosts& ghosts, const Images& images, Func&& f) const
        {
            const auto level       = min_m.level();
            const auto shift_x     = shift[0];
            const auto shift_index = xt::view(shift, xt::range(1, xt::placeholders::_));

            auto above = intersection(translate(intersection(images[level], min_p), shift), intersection(ghosts[level], max_p));
            above(
                [&](const auto& i, const auto& index)
                {
                    f(i, index, i - shift_x, index - shift_index);
                });
            auto below = intersection(translate(intersection(images[level], max_m), -shift), intersection(ghosts[level], min_m));
            below(
                [&](const auto& i, const auto& index)
                {
                    f(i, index, i + shift_x, index + shift_index);
                });
        }
    };
}
