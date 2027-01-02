// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "static_algorithm.hpp"
#include "stencil.hpp"
#include "subset/node.hpp"
#include "timers.hpp"

namespace samurai
{
    /**
     * The domain of a mesh in cells, at every level, with the sets that
     * depend on it alone: its corners, its faces and its incomplete cells.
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
        using value_t                    = typename lca_type::value_t;
        using indices_t                  = std::array<value_t, ca_type::dim>;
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

        /**
         * The smallest start (min_indices) and the largest end (max_indices)
         * of the intervals of the domain at the finest level of the mesh,
         * along each direction: cells()[max_level].min_indices() and
         * max_indices(), computed once. Both are 0 for an empty domain.
         *
         * Computing them scans every interval of the domain, which is global:
         * its size grows with the number of ranks, while the periodic
         * exchanges and the interface traversals read them for every level,
         * direction and neighbour, at every mesh.
         */
        const indices_t& min_indices() const;
        const indices_t& max_indices() const;

        /**
         * The cells of the domain at the finest level whose neighbours along
         * every non-zero component of `direction` are outside the domain.
         *
         * @param direction components in {-1, 0, 1}, at least two of them
         * non-zero: a corner in 2D, a corner or an edge in 3D.
         * @throws std::invalid_argument for any other direction.
         */
        const lca_type& corner(const DirectionVector<dim>& direction) const;

        /**
         * The cells of the domain at `level` whose neighbour in `direction` is
         * outside the domain.
         *
         * @param level from 0 to `CellArray::max_size`; the face is empty at a
         * level where the domain is.
         * @param direction a cartesian direction: one component equal to 1 or
         * -1, the others 0.
         * @throws std::invalid_argument for any other direction.
         */
        const lca_type& face(std::size_t level, const DirectionVector<dim>& direction) const;

        /**
         * The cells of the domain at `level` that its faces cut: those that
         * the domain at the finest level of the mesh covers only in part.
         * Empty when the domain is a set of whole cells of `level`. Computed
         * once for every level.
         *
         * @param level from 0 to `CellArray::max_size`.
         */
        const lca_type& incomplete_cells(std::size_t level) const;

        void set_origin_point(const coords_t& origin_point);
        void set_scaling_factor(double scaling_factor);
        void box_like(std::size_t min_level, std::size_t max_level);

      private:

        void construct_corners(std::size_t max_level);
        void construct_faces();
        void construct_incomplete_cells(std::size_t max_level);

        // A direction with components in {-1, 0, 1} read as a number in base 3.
        static constexpr std::size_t n_direction_codes = []
        {
            std::size_t n = 1;
            for (std::size_t d = 0; d < dim; ++d)
            {
                n *= 3;
            }
            return n;
        }();

        static std::size_t n_unit_components(const DirectionVector<dim>& direction);
        static std::size_t corner_index(const DirectionVector<dim>& direction);
        static std::size_t face_index(const DirectionVector<dim>& direction);

        ca_type m_cells;
        indices_t m_min_indices{};
        indices_t m_max_indices{};
        // Indexed by corner_index: the slots of the other directions stay empty.
        std::array<lca_type, n_direction_codes> m_corners;
        std::array<ca_type, 2 * dim> m_faces;
        ca_type m_incomplete_cells;
    };

    template <class CellArray>
    Domain<CellArray>::Domain(ca_type cells, std::size_t max_level)
        : m_cells(std::move(cells))
    {
        const auto& finest = m_cells[max_level];
        if (!finest.empty())
        {
            m_min_indices = finest.min_indices();
            m_max_indices = finest.max_indices();
        }
        construct_corners(max_level);
        construct_faces();
        construct_incomplete_cells(max_level);
    }

    template <class CellArray>
    SAMURAI_INLINE auto Domain<CellArray>::cells() const -> const ca_type&
    {
        return m_cells;
    }

    template <class CellArray>
    SAMURAI_INLINE auto Domain<CellArray>::min_indices() const -> const indices_t&
    {
        return m_min_indices;
    }

    template <class CellArray>
    SAMURAI_INLINE auto Domain<CellArray>::max_indices() const -> const indices_t&
    {
        return m_max_indices;
    }

    // The number of non-zero components of `direction`, or 0 when one of its
    // components is not in {-1, 0, 1}.
    template <class CellArray>
    std::size_t Domain<CellArray>::n_unit_components(const DirectionVector<dim>& direction)
    {
        std::size_t n = 0;
        for (std::size_t d = 0; d < dim; ++d)
        {
            if (direction[d] < -1 || direction[d] > 1)
            {
                return 0;
            }
            n += direction[d] != 0 ? std::size_t{1} : std::size_t{0};
        }
        return n;
    }

    template <class CellArray>
    std::size_t Domain<CellArray>::corner_index(const DirectionVector<dim>& direction)
    {
        if (n_unit_components(direction) < 2)
        {
            throw std::invalid_argument(
                fmt::format("Domain::corner: the direction {{{}}} must have components in {{-1, 0, 1}}, at least two of them non-zero",
                            fmt::join(direction, ", ")));
        }
        std::size_t code = 0;
        for (std::size_t d = 0; d < dim; ++d)
        {
            code = 3 * code + static_cast<std::size_t>(direction[d] + 1);
        }
        return code;
    }

    template <class CellArray>
    std::size_t Domain<CellArray>::face_index(const DirectionVector<dim>& direction)
    {
        if (n_unit_components(direction) != 1)
        {
            throw std::invalid_argument(fmt::format("Domain::face: the direction {{{}}} must be cartesian", fmt::join(direction, ", ")));
        }
        const std::size_t d = find_direction_index(direction);
        return 2 * d + (direction[d] > 0 ? 0 : 1);
    }

    template <class CellArray>
    auto Domain<CellArray>::corner(const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_corners[corner_index(direction)];
    }

    template <class CellArray>
    auto Domain<CellArray>::face(std::size_t level, const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_faces[face_index(direction)][level];
    }

    template <class CellArray>
    auto Domain<CellArray>::incomplete_cells(std::size_t level) const -> const lca_type&
    {
        return m_incomplete_cells[level];
    }

    template <class CellArray>
    void Domain<CellArray>::set_origin_point(const coords_t& origin_point)
    {
        m_cells.set_origin_point(origin_point);
        for (auto& corner_cells : m_corners)
        {
            corner_cells.set_origin_point(origin_point);
        }
        for (auto& faces : m_faces)
        {
            faces.set_origin_point(origin_point);
        }
        m_incomplete_cells.set_origin_point(origin_point);
    }

    template <class CellArray>
    void Domain<CellArray>::set_scaling_factor(double scaling_factor)
    {
        m_cells.set_scaling_factor(scaling_factor);
        for (auto& corner_cells : m_corners)
        {
            corner_cells.set_scaling_factor(scaling_factor);
        }
        for (auto& faces : m_faces)
        {
            faces.set_scaling_factor(scaling_factor);
        }
        m_incomplete_cells.set_scaling_factor(scaling_factor);
    }

    template <class CellArray>
    void Domain<CellArray>::box_like(std::size_t min_level, std::size_t max_level)
    {
        for (std::size_t level = min_level; level <= max_level; ++level)
        {
            m_cells[level].box_like();
        }
        construct_incomplete_cells(max_level);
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
                                    m_corners[corner_index(direction)] = difference(domain_lca,
                                                                                    union_(translate(domain_lca, nonzero_shifts[I])...))
                                                                             .to_lca(domain_lca.origin_point(), domain_lca.scaling_factor());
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
            [&](const auto& direction)
            {
                auto& faces = m_faces[face_index(direction)];
                faces.set_origin_point(m_cells.origin_point());
                faces.set_scaling_factor(m_cells.scaling_factor());
                for (std::size_t level = 0; level <= ca_type::max_size; ++level)
                {
                    const auto& domain = m_cells[level];
                    if (!domain.empty())
                    {
                        faces[level] = lca_type(difference(domain, translate(domain, -direction)),
                                                domain.origin_point(),
                                                domain.scaling_factor());
                    }
                }
            });
    }

    template <class CellArray>
    void Domain<CellArray>::construct_incomplete_cells(std::size_t max_level)
    {
        ScopedTimer timer("construct_incomplete_cells");

        m_incomplete_cells = ca_type{};
        m_incomplete_cells.set_origin_point(m_cells.origin_point());
        m_incomplete_cells.set_scaling_factor(m_cells.scaling_factor());
        const std::size_t nb_cells = m_cells[max_level].nb_cells();
        for (std::size_t level = max_level; level-- > 0;)
        {
            const auto& domain = m_cells[level];
            if (domain.empty() || domain.nb_cells() << (dim * (max_level - level)) == nb_cells)
            {
                continue;
            }
            // a cell is incomplete when one of its children is outside the domain, or is itself incomplete
            const lca_type outside(difference(self(domain).on(level + 1), m_cells[level + 1]));
            auto& incomplete = m_incomplete_cells[level];
            incomplete = lca_type(union_(outside, m_incomplete_cells[level + 1]).on(level), domain.origin_point(), domain.scaling_factor());
        }
    }
}
