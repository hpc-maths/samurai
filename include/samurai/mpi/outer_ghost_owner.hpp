// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "../bc/outer_ghost_selection.hpp"
#include "../boundary.hpp"
#include "../stencil.hpp"
#include "../subset/node.hpp"

namespace samurai
{
    /**
     * The ghosts of a level outside the domain that lie beyond its faces in several cartesian
     * directions, grouped by the directions that do not give their value at the end of
     * update_outer_ghosts: at a re-entrant corner, where the outer layers of several directions
     * overlap, those other than the direction that writes a ghost last (see
     * detail::outer_layers_delegated_to_other_directions). The result of outer_layers_delegated. Empty on a box,
     * where each ghost lies beyond a single face.
     */
    template <class Mesh>
    class OuterGhostsDelegatedByDirection
    {
      public:

        using lca_t                               = typename Mesh::lca_type;
        static constexpr std::size_t n_directions = 2 * Mesh::dim;

        explicit OuterGhostsDelegatedByDirection(std::array<lca_t, n_directions> delegated)
            : m_delegated(std::move(delegated))
        {
        }

        /// The ghosts beyond the faces in the cartesian direction `direction` whose value another
        /// direction gives: empty for a periodic direction and on a box.
        /// @throws std::invalid_argument unless `direction` is 1 or -1 along one axis and 0 along the others
        const lca_t& delegated_by(const DirectionVector<Mesh::dim>& direction) const
        {
            std::size_t axis      = Mesh::dim;
            std::size_t n_nonzero = 0;
            for (std::size_t d = 0; d < Mesh::dim; ++d)
            {
                if (direction[d] != 0)
                {
                    axis = d;
                    ++n_nonzero;
                }
            }
            if (n_nonzero != 1 || (direction[axis] != 1 && direction[axis] != -1))
            {
                throw std::invalid_argument(fmt::format("OuterGhostsDelegatedByDirection::delegated_by: the direction {{{}}} is not cartesian",
                                                        fmt::join(direction, ", ")));
            }
            return m_delegated[detail::cartesian_direction_index(axis, direction)];
        }

      private:

        std::array<lca_t, n_directions> m_delegated;
    };

    /**
     * The ghosts of `level` outside the domain whose value each cartesian direction delegates to another one,
     * from the cells and the reference this rank knows: its own and those its neighbours sent (see
     * detail::outer_layers_delegated_to_other_directions). Computed once per level for all the neighbours.
     */
    template <class Mesh>
    OuterGhostsDelegatedByDirection<Mesh> outer_layers_delegated(const Mesh& mesh, std::size_t level)
    {
        // the mesh of this rank and the copies of its neighbours
        const auto for_each_mesh = [&](auto&& g)
        {
            g(mesh);
#ifdef SAMURAI_WITH_MPI
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                g(neighbour.mesh);
            }
#endif
        };
        return OuterGhostsDelegatedByDirection<Mesh>(
            detail::outer_layers_delegated_to_other_directions(mesh, level, detail::outer_ghost_layers(mesh, level), for_each_mesh));
    }

    /**
     * The ghosts outside the domain at `level` that a subdomain owns, among the cells of `held`.
     *
     * A ghost outside the domain belongs to the rank whose subdomain holds the boundary cell that the
     * boundary conditions fill it from: the owned ghosts are the boundary cells of the subdomain
     * pushed out by an offset, minus the whole domain, as the boundary conditions find them (see
     * domain_boundary_outer_layer). Removing the whole domain keeps the cells across a slit or a gap
     * thinner than the ghost width out of the ghosts. This owner is the computing rank of the ghost
     * (see ExchangedCells).
     *
     * The owner is found layer by layer: the ghost at distance `layer` from the boundary in a
     * direction faces the boundary cell layer * direction away. A single translation of ghost_width
     * for all layers would designate the rank holding the cell at distance ghost_width instead, which
     * is wrong as soon as the partition splits the columns next to the boundary. The ghosts outside
     * the domain in several directions (edges, corners) lie beyond no face: the corner extrapolation
     * fills the ghost at corner + offset from the corner cell, so its owner is the subdomain holding
     * that cell.
     *
     * At a re-entrant corner of the domain, a ghost lies beyond the faces of several directions:
     * update_outer_ghosts writes it in those of them whose boundary cells are fine enough, so its owner
     * is that of the direction that writes it last, whatever the B.C. of the field. That direction
     * depends on the levels of the boundary cells, which can belong to other ranks: `delegated` holds,
     * for each direction, the ghosts whose value it leaves to another one (see outer_layers_delegated).
     *
     * The ghosts are given as set expressions, one per face layer and per corner offset: `f(set)` is
     * called on each. Periodic directions have no ghost outside the domain.
     *
     * Every rule that depends on who owns a ghost outside the domain reads this function: the ghosts a
     * rank sends and receives (out_of_domain_ghosts_sent_to, out_of_domain_ghosts_received_from), and
     * the ghosts a rank adds to its reference because a neighbour reads them
     * (Mesh_base::complete_reference_from_neighbours).
     *
     * @param mesh the mesh, for its domain, corners, periodicity and ghost width
     * @param level the level of the ghosts
     * @param delegated the result of outer_layers_delegated(mesh, level)
     * @param owner_subdomain the subdomain of the owner at `level`
     * @param held the cells among which the ghosts are looked for, as a set expression: any cells, a
     * ghost that no rank holds has a single owner too
     * @param f called with each set expression of owned ghosts
     */
    template <class Mesh, class Subdomain, class Held, class Func>
    void for_each_owned_outer_ghosts(const Mesh& mesh,
                                     std::size_t level,
                                     const OuterGhostsDelegatedByDirection<Mesh>& delegated,
                                     const Subdomain& owner_subdomain,
                                     const Held& held,
                                     Func&& f)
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
                auto domain         = self(mesh.domain(level));
                auto boundary_cells = intersection(mesh.domain_face(level, direction), owner_subdomain);
                // each direction fills outer_ghost_layers layers, and keeps the ghosts whose value it gives
                // at the end of the update
                const auto& delegated_here = delegated.delegated_by(direction);
                for (int layer = 1; layer <= detail::outer_ghost_layers(mesh, level); ++layer)
                {
                    f(intersection(held, difference(translate(boundary_cells, layer * direction), domain, delegated_here)));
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
                auto domain       = self(mesh.domain(level));
                auto corner_cells = intersection(self(mesh.corner(direction)).on(level), owner_subdomain);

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
                    f(intersection(held, difference(translate(corner_cells, offset), domain)));
                }
            });
    }

    /**
     * for_each_owned_outer_ghosts with the ghosts each direction delegates computed here, by
     * outer_layers_delegated(mesh, level). Each call computes them again: in a loop over the neighbours,
     * compute them once and call the overload that takes them.
     */
    template <class Mesh, class Subdomain, class Held, class Func>
    void for_each_owned_outer_ghosts(const Mesh& mesh, std::size_t level, const Subdomain& owner_subdomain, const Held& held, Func&& f)
    {
        for_each_owned_outer_ghosts(mesh, level, outer_layers_delegated(mesh, level), owner_subdomain, held, std::forward<Func>(f));
    }
}
