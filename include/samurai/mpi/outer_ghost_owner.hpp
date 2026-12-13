// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>
#include <type_traits>
#include <vector>

#include "../stencil.hpp"
#include "../subset/node.hpp"

namespace samurai
{
    /**
     * The ghosts outside the domain at `level` that a subdomain owns, among the cells of `held`.
     *
     * A ghost outside the domain belongs to the rank whose subdomain holds the inner cell facing it.
     * The owner is found layer by layer: the ghost at distance `layer` from the boundary faces the
     * inner cell at distance `layer`, so it belongs to the subdomain translated by layer * direction.
     * A single translation of ghost_width for all layers would designate the rank holding the cell at
     * distance ghost_width instead, which is wrong as soon as the partition splits the columns next
     * to the boundary. The ghosts outside the domain in several directions (edges, corners) lie in no
     * face band: the corner extrapolation fills the ghost at corner + offset from the inner corner
     * cell, so its owner is the subdomain holding that cell.
     *
     * The ghosts are given as set expressions, one per face layer and per corner offset: `f(set)` is
     * called on each. Periodic directions have no ghost outside the domain.
     *
     * Every rule that depends on who owns a ghost outside the domain reads this function: the ghosts a
     * rank sends and receives (outer_subdomain_corner), and the ghosts a rank adds to its reference
     * because a neighbour reads them (Mesh_base::complete_reference_from_neighbours).
     *
     * @param mesh the mesh, for its domain, corners, periodicity and ghost width
     * @param level the level of the ghosts
     * @param owner_subdomain the subdomain of the owner at `level`
     * @param held the cells among which the ghosts are looked for, as a set expression
     * @param f called with each set expression of owned ghosts
     */
    template <class Mesh, class Subdomain, class Held, class Func>
    void for_each_owned_outer_ghosts(const Mesh& mesh, std::size_t level, const Subdomain& owner_subdomain, const Held& held, Func&& f)
    {
        constexpr std::size_t dim = Mesh::dim;
        const int ghost_width     = mesh.ghost_width();

        for_each_cartesian_direction<dim>(
            [&](auto direction_index, const auto& direction)
            {
                if (mesh.is_periodic(direction_index))
                {
                    return;
                }
                auto domain = self(mesh.domain(level));
                for (int layer = 1; layer <= ghost_width; ++layer)
                {
                    // the ghost layer at distance `layer` from the boundary
                    auto layer_band = difference(translate(domain, layer * direction), translate(domain, (layer - 1) * direction));
                    f(intersection(held, layer_band, translate(self(owner_subdomain), layer * direction)));
                }
            });

        for_each_diagonal_direction<dim>(
            [&](const auto& direction)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    if (direction[d] != 0 && mesh.is_periodic(d))
                    {
                        return;
                    }
                }
                auto corner = self(mesh.corner(direction)).on(level);

                // every offset with 1..ghost_width layers along each non-zero component
                std::vector<std::decay_t<decltype(direction)>> offsets{direction};
                for (std::size_t d = 0; d < dim; ++d)
                {
                    if (direction[d] == 0)
                    {
                        continue;
                    }
                    const std::size_t n = offsets.size();
                    for (int layer = 2; layer <= ghost_width; ++layer)
                    {
                        for (std::size_t k = 0; k < n; ++k)
                        {
                            auto offset = offsets[k];
                            offset[d]   = layer * direction[d];
                            offsets.push_back(offset);
                        }
                    }
                }
                for (const auto& offset : offsets)
                {
                    f(intersection(held, translate(corner, offset), translate(self(owner_subdomain), offset)));
                }
            });
    }
}
