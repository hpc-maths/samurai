// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <utility>
#include <vector>

#include "static_algorithm.hpp"
#include "stencil.hpp"
#include "subset/node.hpp"
#include "timers.hpp"

namespace samurai
{
    /**
     * The domain of a mesh in cells, at every level, with the sets that
     * depend on it alone: its corners and its faces.
     *
     * The domain is global: every mesh built on it holds the same one, on
     * every rank. A mesh therefore shares a single immutable Domain with the
     * meshes built from it (adaptation, load balancing, neighbour meshes)
     * instead of copying it. To change it, copy it, change the copy and share
     * the copy.
     *
     * @tparam CellArray the cell array type of the mesh.
     */
    template <class CellArray>
    class Domain
    {
      public:

        using ca_type                    = CellArray;
        using lca_type                   = typename ca_type::lca_type;
        using coords_t                   = typename lca_type::coords_t;
        static constexpr std::size_t dim = ca_type::dim;

        Domain() = default;

        /**
         * @param cells the domain at every level from 0 to at least
         * `max_level`.
         * @param max_level the finest level of the mesh, at which the corners
         * are computed.
         */
        Domain(ca_type cells, std::size_t max_level);

        // The domain at every level.
        const ca_type& cells() const;

        // The inner cells of the domain at the finest level reachable from
        // outside through the diagonal `direction` only.
        const lca_type& corner(const DirectionVector<dim>& direction) const;

        // The cells of the domain at `level` whose neighbour in the cartesian
        // `direction` is outside the domain.
        const lca_type& face(std::size_t level, const DirectionVector<dim>& direction) const;

        void set_origin_point(const coords_t& origin_point);
        void set_scaling_factor(double scaling_factor);
        void box_like(std::size_t min_level, std::size_t max_level);

      private:

        void construct_corners(std::size_t max_level);
        void construct_faces();

        static std::size_t face_index(const DirectionVector<dim>& direction);

        ca_type m_cells;
        std::vector<lca_type> m_corners;
        std::array<ca_type, 2 * dim> m_faces;
    };

    template <class CellArray>
    Domain<CellArray>::Domain(ca_type cells, std::size_t max_level)
        : m_cells(std::move(cells))
    {
        construct_corners(max_level);
        construct_faces();
    }

    template <class CellArray>
    SAMURAI_INLINE auto Domain<CellArray>::cells() const -> const ca_type&
    {
        return m_cells;
    }

    template <class CellArray>
    auto Domain<CellArray>::corner(const DirectionVector<dim>& direction) const -> const lca_type&
    {
        std::size_t i           = 0;
        std::size_t i_direction = 0;
        for_each_diagonal_direction<dim>(
            [&](const auto& dir)
            {
                if (dir == direction)
                {
                    i_direction = i;
                }
                ++i;
            });

        return m_corners[i_direction];
    }

    template <class CellArray>
    SAMURAI_INLINE std::size_t Domain<CellArray>::face_index(const DirectionVector<dim>& direction)
    {
        assert(is_cartesian(direction) && "a face of the domain needs a cartesian direction");
        const std::size_t d = find_direction_index(direction);
        return 2 * d + (direction[d] > 0 ? 0 : 1);
    }

    template <class CellArray>
    SAMURAI_INLINE auto Domain<CellArray>::face(std::size_t level, const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_faces[face_index(direction)][level];
    }

    template <class CellArray>
    void Domain<CellArray>::set_origin_point(const coords_t& origin_point)
    {
        m_cells.set_origin_point(origin_point);
        for (auto& faces : m_faces)
        {
            faces.set_origin_point(origin_point);
        }
    }

    template <class CellArray>
    void Domain<CellArray>::set_scaling_factor(double scaling_factor)
    {
        m_cells.set_scaling_factor(scaling_factor);
        for (auto& faces : m_faces)
        {
            faces.set_scaling_factor(scaling_factor);
        }
    }

    template <class CellArray>
    void Domain<CellArray>::box_like(std::size_t min_level, std::size_t max_level)
    {
        for (std::size_t level = min_level; level <= max_level; ++level)
        {
            m_cells[level].box_like();
        }
    }

    template <class CellArray>
    void Domain<CellArray>::construct_corners(std::size_t max_level)
    {
        ScopedTimer timer("construct_corners");
        if constexpr (dim > 1)
        {
            using direction_t = DirectionVector<dim>;

            // For a diagonal direction d, the "corner" (inner cells at the boundary corner/edge) is:
            //   domain \ union_{i: d[i] != 0}( translate(domain, e_i * -d[i]) )
            // Only non-zero components are included: a zero component would give
            // translate(domain, 0) = domain, making the union contain the domain itself
            // and the difference empty. This is the correct formula for both true corner
            // directions (all components ±1) and edge directions in 3D (one zero component).
            m_corners.clear();
            const auto& domain_lca = m_cells[max_level];
            for_each_diagonal_direction<dim>(
                [&](const auto& direction)
                {
                    // Collect shifts only for non-zero components
                    std::array<direction_t, dim> nonzero_shifts;
                    std::size_t n = 0;
                    for (std::size_t I = 0; I < dim; ++I)
                    {
                        if (direction[I] != 0)
                        {
                            nonzero_shifts[n].fill(0);
                            nonzero_shifts[n][I] = -direction[I];
                            ++n;
                        }
                    }

                    // union_ needs its operands at compile time: dispatch on n, which
                    // for_each_diagonal_direction guarantees to be in [2, dim]. Only these
                    // counts are instantiated, so nonzero_shifts is never indexed past dim.
                    static_for<2, dim + 1>::apply(
                        [&](auto n_shifts)
                        {
                            if (n == n_shifts())
                            {
                                [&]<std::size_t... I>(std::index_sequence<I...>)
                                {
                                    m_corners.push_back(difference(domain_lca, union_(translate(domain_lca, nonzero_shifts[I])...)).to_lca());
                                }(std::make_index_sequence<n_shifts()>{});
                            }
                        });
                });
        }
    }

    // Like the corners, the faces are computed once for every level instead
    // of at each use.
    template <class CellArray>
    void Domain<CellArray>::construct_faces()
    {
        ScopedTimer timer("construct_domain_faces");

        for_each_cartesian_direction<dim>(
            [&](std::size_t, const auto& direction)
            {
                auto& faces = m_faces[face_index(direction)];
                faces.clear();
                faces.set_origin_point(m_cells.origin_point());
                faces.set_scaling_factor(m_cells.scaling_factor());
                for (std::size_t level = 0; level <= ca_type::max_size; ++level)
                {
                    const auto& domain = m_cells[level];
                    if (!domain.empty())
                    {
                        faces[level] = lca_type(difference(domain, translate(domain, -direction)));
                    }
                }
            });
    }
}
