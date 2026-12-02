// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include "../../../tables/row_lookup.hpp"
#include "flux_h_factor.hpp"
#include "flux_rows.hpp"

// The direct recorder of the flux tables: the rows of a 2D mesh, read from the intervals of its cells. See
// flux_rows.hpp for the rows and their key.
namespace samurai::detail
{
    // Reads the rows of the table from the intervals of the cells and of the reference mesh.
    //
    // Along x, the cells of an interface and its stencil are in one row of the mesh. Along y, a
    // stencil of two cells has them in two consecutive rows. These are the "simple stencils": the
    // stencil cells lie in the row of one of the two cells of the interface and, along y, have no
    // x offset. For these, an interface of a row is the overlap of two intervals, and the storage
    // index of a run of cells is that of its first cell when the run is inside one interval of the
    // reference mesh.
    template <std::size_t S, std::size_t dim>
    class FluxRowsDirect2D
    {
        static_assert(dim == 2);

      public:

        using key_t = FluxRowsKey<S, dim>;
        using row_t = FluxRow<S>;

        template <class Mesh>
        static bool record(const Mesh& mesh, const key_t& key, std::vector<row_t>& flux_rows)
        {
            Recorder<Mesh> recorder(mesh, key, flux_rows);
            return recorder.record();
        }

      private:

        template <class Mesh>
        class Recorder
        {
          public:

            using mesh_id_t  = typename Mesh::mesh_id_t;
            using lca_t      = typename Mesh::lca_type;
            using value_t    = typename Mesh::interval_t::value_t;
            using interval_t = typename Mesh::interval_t;
            using lookup_t   = RowLookup<lca_t>;

            Recorder(const Mesh& mesh, const key_t& key, std::vector<row_t>& flux_rows)
                : m_mesh(mesh)
                , m_cells(mesh[mesh_id_t::cells])
                , m_reference(mesh[mesh_id_t::reference])
                , m_key(key)
                , m_d(key.d)
                , m_rows(flux_rows)
            {
            }

            bool record()
            {
#ifdef SAMURAI_WITH_MPI
                m_has_neighbours = !m_mesh.mpi_neighbourhood().empty();
#endif
                if (m_d > 1 || !simple_stencil())
                {
                    return false;
                }
                m_levels = flux_levels(m_mesh);
                return same_level() && level_jumps() && (m_key.include_boundary == 0 || m_mesh.periodicity()[m_d] || boundary());
            }

          private:

            // The cells of a level, row by row
            struct MeshRow
            {
                value_t y;
                std::size_t first; // the intervals of the row are cells[level][0][first, last)
                std::size_t last;
            };

            const std::vector<MeshRow>& mesh_rows_of(std::size_t level)
            {
                if (m_level_rows.size() <= level)
                {
                    m_level_rows.resize(level + 1);
                    m_row_known.resize(level + 1, false);
                }
                if (!m_row_known[level])
                {
                    m_row_known[level] = true;
                    const auto& lca    = m_cells[level];
                    if (!lca.empty())
                    {
                        auto& level_rows    = m_level_rows[level];
                        const auto& offsets = lca.offsets(1);
                        for (const auto& yi : lca[1])
                        {
                            for (value_t y = yi.start; y < yi.end; ++y)
                            {
                                const auto slot = static_cast<std::size_t>(yi.index + y);
                                level_rows.push_back({y, offsets[slot], offsets[slot + 1]});
                            }
                        }
                    }
                }
                return m_level_rows[level];
            }

            const MeshRow* find_mesh_row(std::size_t level, value_t y)
            {
                const auto& level_rows = mesh_rows_of(level);
                const auto it          = std::lower_bound(level_rows.begin(),
                                                 level_rows.end(),
                                                 y,
                                                 [](const MeshRow& mesh_row, value_t v)
                                                 {
                                                     return mesh_row.y < v;
                                                 });
                return it != level_rows.end() && it->y == y ? &*it : nullptr;
            }

            // Whether the cell x of the row is a cell of the mesh (not a ghost)
            bool has_cell(std::size_t level, const MeshRow& mesh_row, value_t x) const
            {
                const auto& intervals = m_cells[level][0];
                const auto first      = intervals.begin() + static_cast<std::ptrdiff_t>(mesh_row.first);
                const auto last       = intervals.begin() + static_cast<std::ptrdiff_t>(mesh_row.last);
                const auto it         = std::partition_point(first,
                                                     last,
                                                     [x](const interval_t& interval)
                                                     {
                                                         return interval.end <= x;
                                                     });
                return it != last && it->start <= x;
            }

            lookup_t lookup(std::size_t level, value_t y) const
            {
                return lookup_t(m_reference[level], std::array<value_t, 2>{0, y});
            }

            // The storage index of the first of the cells x0..x1 of a row, when they are one after the other
            static bool run(lookup_t& row_lookup, value_t x0, value_t x1, std::size_t& first)
            {
                const auto* interval = row_lookup.interval_of(x0);
                if (interval == nullptr || !interval->contains(x1))
                {
                    return false;
                }
                first = static_cast<std::size_t>(interval->index + x0);
                return true;
            }

            // The interfaces with the neighbour subdomains come after those inside this one, as in the iterators of
            // interface.hpp, and are recorded with them: through the set expressions.
            void neighbours_same_level(std::size_t level)
            {
                if (m_has_neighbours)
                {
                    m_key.record_general(m_mesh, m_rows, GeneralPart{GeneralPart::Kind::same_level_neighbours, level, true});
                }
            }

            void neighbours_jumps(std::size_t level, bool fine_after)
            {
                if (m_has_neighbours)
                {
                    m_key.record_general(m_mesh, m_rows, GeneralPart{GeneralPart::Kind::jump_neighbours, level, fine_after});
                }
            }

            bool simple_stencil()
            {
                bool has_origin    = false;
                bool has_neighbour = false;
                for (std::size_t s = 0; s < S; ++s)
                {
                    const int ox = m_key.offset(s, 0);
                    const int oy = m_key.offset(s, 1);
                    m_dx[s]      = ox;
                    m_dy[s]      = oy;
                    if (m_d == 0 ? oy != 0 : (ox != 0 || oy < 0 || oy > 1))
                    {
                        return false;
                    }
                    has_origin    = has_origin || (ox == 0 && oy == 0);
                    has_neighbour = has_neighbour || (m_d == 0 ? (ox == 1 && oy == 0) : (ox == 0 && oy == 1));
                }
                return has_origin && has_neighbour;
            }

            row_t make_row(std::size_t len, double h, double factor_0, double factor_1) const
            {
                row_t new_row{};
                new_row.len    = len;
                new_row.h      = h;
                new_row.factor = {factor_0, factor_1};
                new_row.cell   = {no_flux_cell, no_flux_cell};
                new_row.mode   = {0, 0};
                return new_row;
            }

            // Interfaces between cells of the same level
            bool same_level()
            {
                for (std::size_t level = m_levels.min_level; level <= m_levels.max_level; ++level)
                {
                    if (m_cells[level].empty())
                    {
                        neighbours_same_level(level);
                        continue;
                    }
                    const double h        = m_mesh.cell_length(level);
                    const double f        = flux_h_factor<dim>(h, h);
                    const auto& intervals = m_cells[level][0];

                    for (const auto& mesh_row : mesh_rows_of(level))
                    {
                        if (m_d == 0)
                        {
                            auto here = lookup(level, mesh_row.y);
                            for (std::size_t k = mesh_row.first; k < mesh_row.last; ++k)
                            {
                                const value_t a = intervals[k].start;
                                const value_t b = intervals[k].end;
                                if (b - a < 2)
                                {
                                    continue;
                                }
                                // the interfaces of x = a, ..., b - 2 with the cell on their right
                                row_t entry = make_row(static_cast<std::size_t>(b - a - 1), h, f, f);
                                for (std::size_t s = 0; s < S; ++s)
                                {
                                    if (!run(here, a + m_dx[s], b - 2 + m_dx[s], entry.stencil[s]))
                                    {
                                        return false;
                                    }
                                }
                                if (!run(here, a, b - 2, entry.cell[0]) || !run(here, a + 1, b - 1, entry.cell[1]))
                                {
                                    return false;
                                }
                                m_rows.push_back(entry);
                            }
                        }
                        else
                        {
                            const MeshRow* above = find_mesh_row(level, mesh_row.y + 1);
                            if (above == nullptr)
                            {
                                continue;
                            }
                            std::array<lookup_t, 2> rows_ref{lookup(level, mesh_row.y), lookup(level, mesh_row.y + 1)};
                            std::size_t a = mesh_row.first;
                            std::size_t b = above->first;
                            while (a < mesh_row.last && b < above->last)
                            {
                                const value_t lo = std::max(intervals[a].start, intervals[b].start);
                                const value_t hi = std::min(intervals[a].end, intervals[b].end);
                                if (lo < hi)
                                {
                                    row_t entry = make_row(static_cast<std::size_t>(hi - lo), h, f, f);
                                    for (std::size_t s = 0; s < S; ++s)
                                    {
                                        if (!run(rows_ref[static_cast<std::size_t>(m_dy[s])], lo, hi - 1, entry.stencil[s]))
                                        {
                                            return false;
                                        }
                                    }
                                    if (!run(rows_ref[0], lo, hi - 1, entry.cell[0]) || !run(rows_ref[1], lo, hi - 1, entry.cell[1]))
                                    {
                                        return false;
                                    }
                                    m_rows.push_back(entry);
                                }
                                if (intervals[a].end < intervals[b].end)
                                {
                                    ++a;
                                }
                                else
                                {
                                    ++b;
                                }
                            }
                        }
                    }
                    neighbours_same_level(level);
                }
                return true;
            }

            // The interface at a level jump: `fine_after` tells whether the fine cell comes after the coarse
            // cell along the direction. The run of positions [lo, hi) is in the row `position_row` of level+1:
            // fine positions inside the coarse cells, next to the fine cells of the row `fine_row`.
            bool jump_row(std::size_t level,
                          bool fine_after,
                          value_t position_row,
                          value_t fine_row,
                          value_t lo,
                          value_t hi,
                          double h_face,
                          double coarse_factor,
                          double fine_factor)
            {
                const auto n = static_cast<std::size_t>(hi - lo);
                row_t entry  = make_row(n, h_face, 0., 0.);

                auto positions = lookup(level + 1, position_row);
                auto fine      = lookup(level + 1, fine_row);
                auto coarse    = lookup(level, position_row >> 1);

                // stencil cells: along x, the row of the positions, shifted; along y, the rows of the positions and of the fine cells
                for (std::size_t s = 0; s < S; ++s)
                {
                    bool ok = false;
                    if (m_d == 0)
                    {
                        const value_t x = lo + m_dx[s] - (fine_after ? 0 : 1);
                        ok              = run(positions, x, x, entry.stencil[s]);
                    }
                    else
                    {
                        // the row m_dy[s] of the stencil, counted from the lower of the two rows
                        const bool lower_is_position = fine_after;
                        const bool on_position       = (m_dy[s] == 0) == lower_is_position;
                        ok                           = run(on_position ? positions : fine, lo, hi - 1, entry.stencil[s]);
                    }
                    if (!ok)
                    {
                        return false;
                    }
                }

                // the fine cell and the coarse cell of the interface
                std::size_t fine_first   = 0;
                std::size_t coarse_first = 0;
                const value_t fine_x     = m_d == 0 ? lo + (fine_after ? 1 : -1) : lo;
                if (!run(fine, fine_x, fine_x + static_cast<value_t>(n - 1), fine_first))
                {
                    return false;
                }
                const value_t coarse_x0 = lo >> 1;
                const value_t coarse_x1 = (hi - 1) >> 1;
                if (!run(coarse, coarse_x0, coarse_x1, coarse_first))
                {
                    return false;
                }
                const std::size_t fine_side   = fine_after ? 1 : 0;
                const std::size_t coarse_side = 1 - fine_side;
                entry.cell[fine_side]         = fine_first;
                entry.cell[coarse_side]       = coarse_first;
                entry.factor[fine_side]       = fine_factor;
                entry.factor[coarse_side]     = coarse_factor;
                entry.mode[coarse_side]       = n == 1 ? 0 : ((lo & 1) == 0 ? 1 : 2);
                m_rows.push_back(entry);
                return true;
            }

            bool level_jumps()
            {
                for (std::size_t level = m_levels.min_level; level < m_levels.jump_max_level; ++level)
                {
                    if (level >= m_mesh.max_level())
                    {
                        continue;
                    }
                    const bool own = !m_cells[level].empty() && !m_cells[level + 1].empty();
                    const std::vector<MeshRow> no_rows;
                    const double h_l           = m_mesh.cell_length(level);
                    const double h_lp1         = m_mesh.cell_length(level + 1);
                    const double coarse_factor = flux_h_factor<dim>(h_lp1, h_l);
                    const double fine_factor   = flux_h_factor<dim>(h_lp1, h_lp1);
                    const auto& fine_intervals = m_cells[level + 1][0];

                    // the fine cells after the coarse cells (A), then before (B)
                    for (const bool fine_after : {true, false})
                    {
                        for (const auto& fine_row : (own ? mesh_rows_of(level + 1) : no_rows))
                        {
                            if (m_d == 0)
                            {
                                // the row of the positions is the row of the fine cells; the coarse cell is next to the end of a run
                                const MeshRow* coarse_row = find_mesh_row(level, fine_row.y >> 1);
                                if (coarse_row == nullptr)
                                {
                                    continue;
                                }
                                for (std::size_t k = fine_row.first; k < fine_row.last; ++k)
                                {
                                    // the position next to the fine cell, inside a coarse cell
                                    const value_t p = fine_after ? fine_intervals[k].start - 1 : fine_intervals[k].end;
                                    if (has_cell(level, *coarse_row, p >> 1)
                                        && !jump_row(level, fine_after, fine_row.y, fine_row.y, p, p + 1, h_lp1, coarse_factor, fine_factor))
                                    {
                                        return false;
                                    }
                                }
                            }
                            else
                            {
                                const value_t position_row = fine_after ? fine_row.y - 1 : fine_row.y + 1;
                                const MeshRow* coarse_row  = find_mesh_row(level, position_row >> 1);
                                if (coarse_row == nullptr)
                                {
                                    continue;
                                }
                                const auto& coarse_intervals = m_cells[level][0];
                                // overlaps of the fine cells with the coarse cells seen at level + 1
                                std::size_t a = fine_row.first;
                                std::size_t b = coarse_row->first;
                                while (a < fine_row.last && b < coarse_row->last)
                                {
                                    const value_t lo = std::max(fine_intervals[a].start, 2 * coarse_intervals[b].start);
                                    const value_t hi = std::min(fine_intervals[a].end, 2 * coarse_intervals[b].end);
                                    if (lo < hi
                                        && !jump_row(level, fine_after, position_row, fine_row.y, lo, hi, h_lp1, coarse_factor, fine_factor))
                                    {
                                        return false;
                                    }
                                    if (fine_intervals[a].end < 2 * coarse_intervals[b].end)
                                    {
                                        ++a;
                                    }
                                    else
                                    {
                                        ++b;
                                    }
                                }
                            }
                        }
                        neighbours_jumps(level, fine_after);
                    }
                }
                return true;
            }

            // The cells of the domain boundary, for a domain that is a rectangle at every level
            bool boundary()
            {
                bool rectangle = true;
                for_each_level(m_mesh,
                               [&](std::size_t level)
                               {
                                   const auto& domain = m_mesh.domain(level);
                                   const auto lo      = domain.min_indices();
                                   const auto hi      = domain.max_indices();
                                   rectangle          = rectangle
                                            && domain.nb_cells()
                                                   == static_cast<std::size_t>(hi[0] - lo[0]) * static_cast<std::size_t>(hi[1] - lo[1]);
                               });
                if (!rectangle)
                {
                    return false;
                }

                bool ok = true;
                for_each_level(m_mesh,
                               [&](std::size_t level)
                               {
                                   ok = ok && boundary_level(level);
                               });
                return ok;
            }

            bool boundary_level(std::size_t level)
            {
                const auto& domain    = m_mesh.domain(level);
                const auto lo         = domain.min_indices();
                const auto hi         = domain.max_indices();
                const double h        = m_mesh.cell_length(level);
                const double f        = flux_h_factor<dim>(h, h);
                const auto& intervals = m_cells[level][0];

                // `after`: the interfaces in the direction (the cell on the side 0), else in the opposite direction
                for (const bool after : {true, false})
                {
                    const int shift = after ? 0 : -1; // stencil cells are those of the stencil, shifted by -direction for the opposite
                                                      // direction
                    // adds the interface of the run [x0, x1] of the row y, with the stencil rows and offsets of the direction
                    auto add = [&](value_t y, value_t x0, value_t x1) -> bool
                    {
                        row_t entry = make_row(static_cast<std::size_t>(x1 - x0 + 1), h, after ? f : 0., after ? 0. : f);
                        auto here   = lookup(level, y);
                        std::array<lookup_t, 2> rows_ref{lookup(level, y + shift), lookup(level, y + 1 + shift)};
                        for (std::size_t s = 0; s < S; ++s)
                        {
                            bool ok = false;
                            if (m_d == 0)
                            {
                                ok = run(here, x0 + m_dx[s] + shift, x1 + m_dx[s] + shift, entry.stencil[s]);
                            }
                            else
                            {
                                ok = run(rows_ref[static_cast<std::size_t>(m_dy[s])], x0, x1, entry.stencil[s]);
                            }
                            if (!ok)
                            {
                                return false;
                            }
                        }
                        std::size_t cell = 0;
                        if (!run(here, x0, x1, cell))
                        {
                            return false;
                        }
                        entry.cell[after ? 0 : 1] = cell;
                        m_rows.push_back(entry);
                        return true;
                    };

                    if (m_d == 0)
                    {
                        const value_t edge = after ? hi[0] - 1 : lo[0];
                        for (const auto& mesh_row : mesh_rows_of(level))
                        {
                            const auto& cell_interval = after ? intervals[mesh_row.last - 1] : intervals[mesh_row.first];
                            if (after ? cell_interval.end - 1 == edge : cell_interval.start == edge)
                            {
                                if (!add(mesh_row.y, edge, edge))
                                {
                                    return false;
                                }
                            }
                        }
                    }
                    else
                    {
                        const value_t edge      = after ? hi[1] - 1 : lo[1];
                        const MeshRow* mesh_row = find_mesh_row(level, edge);
                        if (mesh_row != nullptr)
                        {
                            for (std::size_t k = mesh_row->first; k < mesh_row->last; ++k)
                            {
                                if (!add(edge, intervals[k].start, intervals[k].end - 1))
                                {
                                    return false;
                                }
                            }
                        }
                    }
                }
                return true;
            }

            const Mesh& m_mesh;
            const typename Mesh::ca_type& m_cells;
            const typename Mesh::ca_type& m_reference;
            const key_t& m_key;
            std::size_t m_d;
            std::vector<row_t>& m_rows;
            FluxLevels m_levels{};
            bool m_has_neighbours = false;
            std::array<int, S> m_dx{};
            std::array<int, S> m_dy{};
            std::vector<std::vector<MeshRow>> m_level_rows;
            std::vector<bool> m_row_known;
        };
    };

    template <std::size_t S, std::size_t dim>
    template <class Mesh>
    bool FluxRowsKey<S, dim>::record_direct(const Mesh& mesh, std::vector<entry_type>& flux_rows) const
    {
        if constexpr (dim == 2)
        {
            return FluxRowsDirect2D<S, dim>::record(mesh, *this, flux_rows);
        }
        else
        {
            return false;
        }
    }
}
