// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "level_cell_list.hpp"
#include "static_algorithm.hpp"
#include "stencil.hpp"
#include "subset/node.hpp"
#include "timers.hpp"

namespace samurai
{
    namespace detail
    {
        // Whether `cells` covers its bounding box, read from its intervals:
        // LevelCellArray::is_box() only tells a flag, which box_like() sets on
        // any cells and which a box rebuilt from its cells does not have.
        template <class LCA>
        bool fills_its_bounding_box(const LCA& cells)
        {
            if (cells.empty())
            {
                return true;
            }
            const std::size_t n_cells      = cells.nb_cells();
            std::size_t n_cells_of_the_box = 1;
            for (const auto& [min, max] : cells.minmax_indices())
            {
                // the extent of sparse cells may not fit in the type of the indices
                const auto extent = static_cast<std::size_t>(static_cast<std::int64_t>(max) - static_cast<std::int64_t>(min));
                // stops before the product exceeds n_cells: it cannot overflow
                if (extent > n_cells / n_cells_of_the_box)
                {
                    return false;
                }
                n_cells_of_the_box *= extent;
            }
            return n_cells == n_cells_of_the_box;
        }
    }

    /**
     * The domain of a mesh in cells, at every level, with the sets that
     * depend on it alone: its corners, its faces, and the cells outside it
     * that lie beyond its faces in several directions.
     *
     * The domain is global: every mesh built on it holds the same one, on
     * every rank. A mesh therefore shares a single immutable Domain with the
     * meshes built from it (adaptation, load balancing, neighbour meshes)
     * instead of copying it. To change it, copy it, change the copy and share
     * the copy.
     *
     * The overlaps of the outer layers (direction_overlap) also depend on the
     * ghost width, which belongs to the domain: they always match
     * ghost_width(). Meshes of the same ghost width share the domain; a mesh
     * of another one holds a copy whose overlaps are computed again.
     *
     * The references that the accessors return are valid as long as the
     * Domain is neither modified nor destroyed.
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
         * @param ghost_width the width of the outer layers whose overlaps
         * direction_overlap gives. With 0, the default, there is no outer layer
         * and every overlap is empty until set_ghost_width.
         * @throws std::invalid_argument if `ghost_width` is negative.
         */
        Domain(ca_type cells, std::size_t max_level, int ghost_width = 0);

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
         * The cells of `level` outside the domain, within ghost_width() cells
         * of its faces in `direction` and of its faces in another direction: at a re-entrant corner, or across a slit thinner
         * than two ghost widths. The directions that share a ghost must agree
         * on the one that gives its value (see
         * detail::outer_layers_delegated_to_other_directions).
         *
         * Read from the cells: empty on a box, however it was built, and at a
         * level where the domain is.
         *
         * @throws std::invalid_argument unless `direction` is cartesian.
         */
        const lca_type& direction_overlap(std::size_t level, const DirectionVector<dim>& direction) const;

        /**
         * Whether direction_overlap is not empty for some level and direction.
         * The domain is global: every rank gets the same answer.
         */
        bool has_direction_overlaps() const;

        /**
         * The width of the outer layers whose overlaps direction_overlap
         * gives: 0 unless the constructor or set_ghost_width was given one.
         */
        int ghost_width() const;

        /**
         * Changes the ghost width, and replaces the overlaps of the directions
         * by those of the new one. The cells, corners and faces are kept.
         *
         * @throws std::invalid_argument if `ghost_width` is negative: the
         * domain is then left as it was.
         */
        void set_ghost_width(int ghost_width);

        void set_origin_point(const coords_t& origin_point);
        void set_scaling_factor(double scaling_factor);
        void box_like(std::size_t min_level, std::size_t max_level);

      private:

        void construct_corners(std::size_t max_level);
        void construct_faces();
        void construct_direction_overlaps();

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
        // `function` is the one the message of the error names.
        static std::size_t face_index(const DirectionVector<dim>& direction, const char* function);
        // `ghost_width`, if it is not negative.
        static int checked_ghost_width(int ghost_width, const char* function);

        ca_type m_cells;
        indices_t m_min_indices{};
        indices_t m_max_indices{};
        // Indexed by corner_index: the slots of the other directions stay empty.
        std::array<lca_type, n_direction_codes> m_corners;
        std::array<ca_type, 2 * dim> m_faces;
        std::array<ca_type, 2 * dim> m_direction_overlaps; // indexed as the faces
        int m_ghost_width             = 0;
        bool m_has_direction_overlaps = false;
    };

    template <class CellArray>
    Domain<CellArray>::Domain(ca_type cells, std::size_t max_level, int ghost_width)
        : m_cells(std::move(cells))
        , m_ghost_width(checked_ghost_width(ghost_width, "Domain"))
    {
        const auto& finest = m_cells[max_level];
        if (!finest.empty())
        {
            m_min_indices = finest.min_indices();
            m_max_indices = finest.max_indices();
        }
        construct_corners(max_level);
        construct_faces();
        construct_direction_overlaps();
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
    std::size_t Domain<CellArray>::face_index(const DirectionVector<dim>& direction, const char* function)
    {
        if (n_unit_components(direction) != 1)
        {
            throw std::invalid_argument(
                fmt::format("Domain::{}: the direction {{{}}} must be cartesian", function, fmt::join(direction, ", ")));
        }
        const std::size_t d = find_direction_index(direction);
        return 2 * d + (direction[d] > 0 ? 0 : 1);
    }

    template <class CellArray>
    int Domain<CellArray>::checked_ghost_width(int ghost_width, const char* function)
    {
        if (ghost_width < 0)
        {
            throw std::invalid_argument(fmt::format("Domain::{}: the ghost width {} must not be negative", function, ghost_width));
        }
        return ghost_width;
    }

    template <class CellArray>
    auto Domain<CellArray>::corner(const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_corners[corner_index(direction)];
    }

    template <class CellArray>
    auto Domain<CellArray>::face(std::size_t level, const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_faces[face_index(direction, "face")][level];
    }

    template <class CellArray>
    auto Domain<CellArray>::direction_overlap(std::size_t level, const DirectionVector<dim>& direction) const -> const lca_type&
    {
        return m_direction_overlaps[face_index(direction, "direction_overlap")][level];
    }

    template <class CellArray>
    bool Domain<CellArray>::has_direction_overlaps() const
    {
        return m_has_direction_overlaps;
    }

    template <class CellArray>
    int Domain<CellArray>::ghost_width() const
    {
        return m_ghost_width;
    }

    template <class CellArray>
    void Domain<CellArray>::set_ghost_width(int ghost_width)
    {
        m_ghost_width = checked_ghost_width(ghost_width, "set_ghost_width");
        construct_direction_overlaps();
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
        for (auto& overlaps : m_direction_overlaps)
        {
            overlaps.set_origin_point(origin_point);
        }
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
        for (auto& overlaps : m_direction_overlaps)
        {
            overlaps.set_scaling_factor(scaling_factor);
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
                auto& faces = m_faces[face_index(direction, "construct_faces")];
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
    void Domain<CellArray>::construct_direction_overlaps()
    {
        ScopedTimer timer("construct_direction_overlaps");
        using lcl_type = LevelCellList<dim, typename ca_type::interval_t>;

        ca_type no_overlap;
        no_overlap.set_origin_point(m_cells.origin_point());
        no_overlap.set_scaling_factor(m_cells.scaling_factor());
        m_direction_overlaps.fill(no_overlap);
        m_has_direction_overlaps = false;
        for (std::size_t level = 0; level <= ca_type::max_size; ++level)
        {
            const auto& domain = m_cells[level];
            // beyond a box, each ghost lies beyond the faces of a single direction
            if (detail::fills_its_bounding_box(domain))
            {
                continue;
            }
            const lcl_type no_cells(level, domain.origin_point(), domain.scaling_factor());

            // the cells outside the domain within the ghost width of the faces of each direction
            std::array<lca_type, 2 * dim> layers;
            for_each_cartesian_direction<dim>(
                [&](const auto& direction)
                {
                    auto cells = no_cells;
                    for (int layer = 1; layer <= m_ghost_width; ++layer)
                    {
                        difference(translate(face(level, direction), layer * direction), domain)(
                            [&](const auto& i, const auto& index)
                            {
                                cells[index].add_interval(i);
                            });
                    }
                    layers[face_index(direction, "construct_direction_overlaps")] = lca_type(cells);
                });

            std::array<lcl_type, 2 * dim> overlaps;
            overlaps.fill(no_cells);
            for (std::size_t a = 0; a < layers.size(); ++a)
            {
                for (std::size_t b = a + 1; b < layers.size(); ++b)
                {
                    intersection(layers[a], layers[b])(
                        [&](const auto& i, const auto& index)
                        {
                            overlaps[a][index].add_interval(i);
                            overlaps[b][index].add_interval(i);
                            m_has_direction_overlaps = true;
                        });
                }
            }
            for (std::size_t k = 0; k < overlaps.size(); ++k)
            {
                m_direction_overlaps[k][level] = lca_type(overlaps[k]);
            }
        }
    }
}
