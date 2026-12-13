// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

// update_ghost_mr: multiresolution ghost update.
//
// Public API (namespace samurai):
//   update_ghost_mr(field, others...)      time and run the MR ghost update
//   update_ghost_mr(tuple / Field_tuple)   tuple dispatch
//   update_ghost_mr_if_needed(...)         deprecated, see update_ghost_if_needed.hpp
//
// Implementation (namespace samurai::detail):
//   update_ghost_mr_aggregated(...)        the algorithm below
//   exchange_subdomains_merged(...)        one non-blocking, field-merged
//                                          subdomain exchange per neighbour,
//                                          from the plan of the mesh
//
// This header is included last by update.hpp: the algorithm calls
// update_ghost_periodic and update_outer_ghosts. It pulls only those helper
// headers, so there is no mutual include with update.hpp.
//
// Algorithm. Per level (top-down then bottom-up), the subdomain ghosts of all
// fields are exchanged in a single non-blocking round per neighbour: fields are
// independent, so they are packed into one buffer per neighbour and the
// receives are posted before the sends. Periodic ghosts keep their per-dimension
// ordering through update_ghost_periodic. What is deliberately NOT merged:
//   - across levels: the projection reference[L] -> proj_cells[L-1] reads ghosts
//     synchronised at level L (inter-level wavefront);
//   - subdomain vs periodic, and periodic dim vs dim: a periodic send reads
//     field(level, i - shift), which is not restricted to mesh.subdomain(level) and
//     may thus read a subdomain ghost just synchronised, and periodic dimensions
//     accumulate at corners — hence the subdomain -> periodic -> dim ordering.

#include <algorithm>
#include <cassert>
#include <iterator>
#include <type_traits>
#include <vector>

#include "../algorithm.hpp"
#include "../field.hpp"
#include "../numeric/prediction.hpp"
#include "../numeric/projection.hpp"
#include "../timers.hpp"

#include "../mpi/exchange_plan.hpp" // exchange_on_plan
#include "ghost_entries.hpp"        // field_projection_table, field_prediction_table
#include "update_outer_ghost.hpp"   // update_outer_ghosts
#include "update_periodic.hpp"      // update_ghost_periodic

#ifdef SAMURAI_WITH_MPI
#include <boost/mpi.hpp>
#include <boost/serialization/vector.hpp>
namespace mpi = boost::mpi;
#endif

namespace samurai::detail
{
    // Field-merged subdomain ghost exchange of `level`, from the plan of the
    // mesh: one message per neighbour carries the ghosts of the interface and
    // the out-of-domain ghosts of every field, in the order [field, other_fields...].
    // The result is identical to exchanging each field on its own. The fields
    // hold the cells of field.mesh(), so the storage indices of its plan.
    template <class Field, class... Fields>
    void exchange_subdomains_merged([[maybe_unused]] PlanBuffers<typename Field::value_type>& buffers,
                                    [[maybe_unused]] std::size_t level,
                                    [[maybe_unused]] Field& field,
                                    [[maybe_unused]] Fields&... other_fields)
    {
#ifdef SAMURAI_WITH_MPI
        using value_t = typename Field::value_type;
        static_assert((std::is_same_v<value_t, typename Fields::value_type> && ...),
                      "aggregated ghost update requires all fields to share the same value_type");

        constexpr std::size_t values = (Field::n_comp + ... + Fields::n_comp);
        exchange_on_plan<value_t>(
            field.mesh().exchange_plan(),
            level,
            ExchangedCells::interface_and_out_of_domain_ghosts,
            PlanMessage::field_values,
            values,
            buffers,
            [&](std::span<const StorageRun> runs, value_t* out)
            {
                const auto pack = [&](const auto& f)
                {
                    constexpr std::size_t n_comp = std::decay_t<decltype(f)>::n_comp;
                    const auto* data             = f.data();
                    for (const auto& run : runs)
                    {
                        out = std::copy(data + run.at * n_comp, data + (run.at + run.len) * n_comp, out);
                    }
                };
                pack(field);
                (pack(other_fields), ...);
                return out;
            },
            [&](std::span<const StorageRun> runs, const value_t* in)
            {
                const auto unpack = [&](auto& f)
                {
                    constexpr std::size_t n_comp = std::decay_t<decltype(f)>::n_comp;
                    auto* data                   = f.data();
                    for (const auto& run : runs)
                    {
                        std::copy(in, in + run.len * n_comp, data + run.at * n_comp);
                        in += run.len * n_comp;
                    }
                };
                unpack(field);
                (unpack(other_fields), ...);
                return in;
            });
#endif // SAMURAI_WITH_MPI
    }

    // Aggregated counterpart of update_ghost_mr. Same multiresolution
    // top-down / bottom-up structure; only the subdomain exchange is
    // field-merged and non-blocking. The periodic exchange keeps its
    // per-dimension ordering (see header note) by delegating to
    // update_ghost_periodic.
    template <class Field, class... Fields>
    void update_ghost_mr_aggregated(Field& field, Fields&... other_fields)
    {
        constexpr std::size_t dim        = Field::dim;
        constexpr std::size_t pred_order = Field::mesh_t::config_t::prediction_stencil_radius;
        const auto projected_ghosts      = field_projection_table<dim>();
        const auto predicted_ghosts      = field_prediction_table<dim, pred_order>();

        // Field by field, each on the tables of its own mesh: the fields need
        // not share a mesh.
        // row kernels: the rows the tables keep, not one entry per cell
        auto project = [&](auto& f, std::size_t level)
        {
            for_each_table_entry(f.mesh(),
                                 projected_ghosts(level),
                                 [&](const auto& row, std::span<const std::size_t> pool)
                                 {
                                     project_row(f, row, pool);
                                 });
        };
        auto predict = [&](auto& f, std::size_t level)
        {
            for_each_table_entry(f.mesh(),
                                 predicted_ghosts(level),
                                 [&](const auto& row, std::span<const std::size_t> pool)
                                 {
                                     predict_row<pred_order>(f, row, pool);
                                 });
        };

        const auto& mesh      = field.mesh();
        auto max_level        = mesh.max_level();
        std::size_t min_level = 0;

        // The buffers of the exchanges of the update, kept from one level to the next
        PlanBuffers<typename Field::value_type> plan_buffers;

        for (std::size_t level = max_level + 1; level-- > min_level;)
        {
            exchange_subdomains_merged(plan_buffers, level, field, other_fields...);
            update_ghost_periodic(level, field, other_fields...);
            update_outer_ghosts(level, field, other_fields...);
            // Second subdomain sync, required for decomposition independence:
            // update_outer_ghosts recomputes the outer/B.C. ghosts locally, but
            // for non-stripe partitions the owner-computed outer values (see
            // out_of_domain_ghosts_sent_to) must still be redistributed to every rank
            // that references them.
            exchange_subdomains_merged(plan_buffers, level, field, other_fields...);
#ifdef SAMURAI_WITH_MPI
            // update_outer_ghosts copied the corner ghosts of this level down to
            // level-1 and level-2 before this exchange; copy them again now that
            // the corner ghosts of the neighbours have arrived.
            project_outer_corners_below(level, field, other_fields...);
#endif
            update_ghost_periodic(level, field, other_fields...);

            if (level > min_level)
            {
                project(field, level - 1);
                (project(other_fields, level - 1), ...);
            }
        }

        for (std::size_t level = min_level + 1; level <= max_level; ++level)
        {
            predict(field, level);
            (predict(other_fields, level), ...);
            exchange_subdomains_merged(plan_buffers, level, field, other_fields...);
            update_ghost_periodic(level, field, other_fields...);
        }

        field.ghosts_updated() = true;
        ((other_fields.ghosts_updated() = true), ...);
    }
} // namespace samurai::detail

namespace samurai
{
    // Deprecated: update_ghost_if_needed (update_ghost_if_needed.hpp) also handles AMR
    // meshes and does the same on the others.
    template <class Field, class... Fields>
    [[deprecated("Use update_ghost_if_needed instead")]] void update_ghost_mr_if_needed(Field& field, Fields&... other_fields)
    {
        if (!field.ghosts_updated())
        {
            update_ghost_mr(field);
        }
        ((other_fields.ghosts_updated() ? void() : update_ghost_mr(other_fields)), ...);
    }

    // Public entry point: times the update and delegates to the aggregated
    // implementation above.
    template <class Field, class... Fields>
    void update_ghost_mr(Field& field, Fields&... other_fields)
    {
        ScopedTimer timer_ghosts("ghost update");
        using mesh_id_t = typename Field::mesh_t::mesh_id_t;
        auto& mesh      = field.mesh();

        detail::update_ghost_mr_aggregated(field, other_fields...);

        timer_ghosts.set_cells(mesh.nb_cells(mesh_id_t::cells));
    }

    SAMURAI_INLINE void update_ghost_mr()
    {
    }

    template <class... T>
    SAMURAI_INLINE void update_ghost_mr(std::tuple<T...>& fields)
    {
        std::apply(
            [](T&... tupleArgs)
            {
                update_ghost_mr(tupleArgs...);
            },
            fields);
    }

    template <class... T>
    SAMURAI_INLINE void update_ghost_mr(Field_tuple<T...>& fields)
    {
        update_ghost_mr(fields.elements());
    }
}
