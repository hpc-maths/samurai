// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include "level_bounding_boxes.hpp"

namespace samurai
{
    /// Which neighbours a rank exchanges with at a level, and what it sends them of a level of cells.
    ///
    /// Two ranks must decide identically whether they exchange something, or one waits for a message
    /// the other does not send. Every such decision of samurai goes through this class, and is taken
    /// from the boxes of the two subdomains, which both ranks hold identically (see
    /// mpi/level_bounding_boxes.hpp), never from the cells that a rank happens to hold of the other.
    ///
    /// - full(): every neighbour takes part in every exchange and is sent whole levels.
    /// - restricted(boxes, margin, periods): a neighbour takes part at a level when the two subdomains
    ///   are less than `margin` cells of that level apart, directly or through a periodic direction,
    ///   and is sent the cells within `margin` of its subdomain or of one of its periodic images.
    template <std::size_t dim>
    class NeighbourhoodScope
    {
      public:

        /// Every neighbour, whole levels.
        static NeighbourhoodScope full()
        {
            return NeighbourhoodScope{};
        }

        /// The neighbours near the subdomain whose boxes are `own_boxes`, within `margin` >= 1 cells, in a
        /// domain whose periods are `periods` (none when empty, see LevelPeriods).
        static NeighbourhoodScope restricted(LevelBoundingBoxes own_boxes, long long margin, LevelPeriods periods = {})
        {
            if (margin < 1)
            {
                throw std::invalid_argument("NeighbourhoodScope::restricted: the margin must be at least one cell, not "
                                            + std::to_string(margin));
            }
            NeighbourhoodScope scope;
            scope.m_restricted = true;
            scope.m_own_boxes  = std::move(own_boxes);
            scope.m_margin     = margin;
            scope.m_periods    = std::move(periods);
            return scope;
        }

        /// The scope of the neighbour of boxes `neighbour_boxes`: what it decides from, the same margin
        /// and periods with its own boxes. Full when this one is.
        NeighbourhoodScope of_neighbour(LevelBoundingBoxes neighbour_boxes) const
        {
            if (!m_restricted)
            {
                return full();
            }
            return restricted(std::move(neighbour_boxes), m_margin, m_periods);
        }

        bool is_restricted() const
        {
            return m_restricted;
        }

        /// The margin in cells, 0 when the scope is full.
        long long margin() const
        {
            return m_margin;
        }

        /// Whether this rank and the neighbour of boxes `neighbour_boxes` exchange at `level`. Both ranks
        /// of a pair give the same answer.
        bool exchanges_with(const LevelBoundingBoxes& neighbour_boxes, std::size_t level) const
        {
            return !m_restricted || are_near<dim>(m_own_boxes, neighbour_boxes, level, m_margin, m_periods);
        }

        /// Whether this rank sends a neighbour its cells of `level` when it sends it a mesh (see
        /// Mesh_base::exchange_neighbour_cells). The test is wider than exchanges_with(), twice the
        /// margin, which is more than what cut_for() keeps: what is kept is what the receiver needs,
        /// the test only keeps the decision independent of the cells.
        bool shares_cells_with(const LevelBoundingBoxes& neighbour_boxes, std::size_t level) const
        {
            return !m_restricted || are_near<dim>(m_own_boxes, neighbour_boxes, level, 2 * m_margin, m_periods);
        }

        /// What a neighbour of boxes `neighbour_boxes` is sent of the cells `lca` of `level`: all of them
        /// when the scope is full, those within the margin of the box of its subdomain, or of one of its
        /// periodic images, otherwise.
        template <class LevelCellArray>
        LevelCellArray cut_for(const LevelCellArray& lca, const LevelBoundingBoxes& neighbour_boxes, std::size_t level) const
        {
            if (!m_restricted)
            {
                return lca;
            }
            const std::array<long long, 3> period = level < m_periods.size() ? m_periods[level] : std::array<long long, 3>{};
            return clip(lca, neighbour_boxes[level], m_margin, period);
        }

      private:

        NeighbourhoodScope() = default;

        bool m_restricted = false;
        LevelBoundingBoxes m_own_boxes;
        long long m_margin = 0;
        LevelPeriods m_periods;
    };
}
