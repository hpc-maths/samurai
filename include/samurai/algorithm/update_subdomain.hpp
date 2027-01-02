// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include <fmt/format.h>

#include "../mpi/exchange_plan.hpp"

namespace samurai
{
    /// Exchanges the tags of the interface between subdomains at `level`, from the plan of the mesh:
    /// each rank receives the tags of the cells of its neighbours, which overwrite its own when `erase`,
    /// and are merged into them with a bitwise or otherwise.
    template <class Field>
    void update_tag_subdomains([[maybe_unused]] std::size_t level, [[maybe_unused]] Field& tag, [[maybe_unused]] bool erase = false)
    {
#ifdef SAMURAI_WITH_MPI
        using value_t                = typename Field::value_type;
        constexpr std::size_t n_comp = Field::n_comp;

        detail::PlanBuffers<value_t> buffers;
        auto* data = tag.data();
        detail::exchange_on_plan<value_t>(
            tag.mesh().exchange_plan(),
            level,
            ExchangedCells::interface,
            detail::PlanMessage::cell_tags,
            n_comp,
            buffers,
            [&](std::span<const StorageRun> runs, value_t* out)
            {
                return detail::pack_runs(runs, data, n_comp, out);
            },
            [&](std::span<const StorageRun> runs, const value_t* in)
            {
                if (erase)
                {
                    return detail::unpack_runs(runs, data, n_comp, in);
                }
                return detail::unpack_runs(runs,
                                           data,
                                           n_comp,
                                           in,
                                           [](value_t* to, const value_t* from, std::size_t n)
                                           {
                                               for (std::size_t c = 0; c < n; ++c)
                                               {
                                                   to[c] = static_cast<value_t>(to[c] | from[c]);
                                               }
                                           });
            });
#endif
    }

    /// Sends the B.C. ghosts of the faces of `axis`, at every level from mesh.min_level() through
    /// mesh.max_level(), from the rank of their boundary cell to the ranks that hold them, once a
    /// scheme has filled them again with the B.C. of that axis (see FV_scheme::apply_directional_bc and
    /// ExchangedCells). apply_field_bc writes the B.C. at these levels only, those that hold cells: the
    /// levels below keep the values of the ghost update, the same on every rank, so they have nothing
    /// to send. Nothing to send when the outer layers of the directions do not overlap, as on a box.
    /// @throws std::invalid_argument when `axis` is not an axis of the field
    template <class Field>
    void update_directional_bc_ghosts([[maybe_unused]] Field& field, std::size_t axis)
    {
        if (axis >= Field::dim)
        {
            throw std::invalid_argument(fmt::format("update_directional_bc_ghosts: axis {} of a field of dimension {}", axis, Field::dim));
        }
#ifdef SAMURAI_WITH_MPI
        const auto& mesh = field.mesh();
        if (!mesh.has_direction_overlaps())
        {
            return;
        }
        detail::PlanBuffers<typename Field::value_type> buffers;
        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            detail::exchange_field_values_on_plan(buffers, level, directional_bc_ghosts(axis), field);
        }
#endif
    }
}
