// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>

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
                for (const auto& run : runs)
                {
                    out = std::copy(data + run.at * n_comp, data + (run.at + run.len) * n_comp, out);
                }
                return out;
            },
            [&](std::span<const StorageRun> runs, const value_t* in)
            {
                for (const auto& run : runs)
                {
                    value_t* to = data + run.at * n_comp;
                    if (erase)
                    {
                        std::copy(in, in + run.len * n_comp, to);
                        in += run.len * n_comp;
                    }
                    else
                    {
                        for (std::size_t c = 0; c < run.len * n_comp; ++c)
                        {
                            to[c] = static_cast<value_t>(to[c] | *in++);
                        }
                    }
                }
                return in;
            });
#endif
    }

    /// Sends the B.C. ghosts of the faces of `axis`, at every level, from the rank of their boundary
    /// cell to the ranks that hold them, once a scheme has filled them again with the B.C. of that axis
    /// (see FV_scheme::apply_directional_bc and ExchangedCells). Nothing to send on a box domain.
    template <class Field>
    void update_directional_bc_ghosts([[maybe_unused]] Field& field, [[maybe_unused]] std::size_t axis)
    {
#ifdef SAMURAI_WITH_MPI
        using value_t                = typename Field::value_type;
        constexpr std::size_t n_comp = Field::n_comp;

        const auto& mesh = field.mesh();
        if (mesh.domain().is_box())
        {
            return;
        }
        detail::PlanBuffers<value_t> buffers;
        auto* data = field.data();
        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            detail::exchange_on_plan<value_t>(
                mesh.exchange_plan(),
                level,
                directional_bc_ghosts(axis),
                detail::PlanMessage::field_values,
                n_comp,
                buffers,
                [&](std::span<const StorageRun> runs, value_t* out)
                {
                    for (const auto& run : runs)
                    {
                        out = std::copy(data + run.at * n_comp, data + (run.at + run.len) * n_comp, out);
                    }
                    return out;
                },
                [&](std::span<const StorageRun> runs, const value_t* in)
                {
                    for (const auto& run : runs)
                    {
                        std::copy(in, in + run.len * n_comp, data + run.at * n_comp);
                        in += run.len * n_comp;
                    }
                    return in;
                });
        }
#endif
    }
}
