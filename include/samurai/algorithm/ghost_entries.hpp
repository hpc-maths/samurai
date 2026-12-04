// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>

#include "../numeric/prediction.hpp"
#include "../static_algorithm.hpp"
#include "../subset/node.hpp"
#include "../tables.hpp"
#include "../tables/cell_ref.hpp"

// The ghosts update_ghost_mr fills by field projection and by prediction, as
// stencil tables, and the kernels that fill them: those of projection_op_
// and of predict_rows.
namespace samurai::detail
{
    //////////////////////////////////////////////////////////////////////
    // Field projection
    //////////////////////////////////////////////////////////////////////

    // The ghosts at `level` filled with the mean of their children at
    // level + 1: s[0] is the ghost, then its children, x changing fastest, so
    // that the children 2x and 2x + 1 of each row follow each other, the rows
    // in the order of static_nested_loop as projection_op_ reads them.
    template <std::size_t dim>
    auto field_projection_table()
    {
        constexpr std::size_t n_children = std::size_t{1} << dim;
        LevelStencil<1 + n_children, dim> stencil{};
        stencil.level_shift.fill(1);
        stencil.level_shift[0] = 0;
        stencil.offsets.fill(0);
        std::size_t k = 1;
        static_nested_loop<dim, 0, 2>(
            [&](const auto& child)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    stencil.offsets(k, d) = child[d];
                }
                ++k;
            });
        return stencil_table(
            [](const auto& mesh, std::size_t level)
            {
                using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                return intersection(mesh[mesh_id_t::reference][level + 1], mesh[mesh_id_t::proj_cells][level]).on(level);
            },
            stencil);
    }

    // The arithmetic of projection_op_: the mean of the children of s[0],
    // s[1] to s[N - 1], summed in double by pairs (2x, 2x + 1) as project_cell
    // does, so that both give the same bits.
    template <class Field, std::size_t N>
    SAMURAI_INLINE void project_entry(Field& field, const StencilEntry<N, Field::dim>& s)
    {
        static_assert(N - 1 == std::size_t{1} << Field::dim, "s[0] and its children");
        constexpr double inv = 1.0 / static_cast<double>(N - 1);
        using sum_t          = std::conditional_t<Field::is_scalar, double, CellValue<double, Field::n_comp>>;
        sum_t sum{};
        for (std::size_t r = 1; r < N; r += 2)
        {
            sum += field[s[r]] + field[s[r + 1]];
        }
        if constexpr (Field::is_scalar)
        {
            field[s[0]] = static_cast<typename Field::value_type>(sum * inv);
        }
        else
        {
            field[s[0]] = sum * inv;
        }
    }

    //////////////////////////////////////////////////////////////////////
    // Prediction
    //////////////////////////////////////////////////////////////////////

    // The ghosts at `level` predicted from level - 1: s[0] is the ghost, then
    // the coarse cells within `radius` of its parent, x changing fastest and
    // the last direction slowest, as predict_rows reads them. The table keeps
    // one run per row of coarse cells, from x/2 - radius: the prediction is a
    // row kernel that reads them through for_each_table_entry, instead of one
    // entry per cell.
    template <std::size_t dim, std::size_t radius>
    auto field_prediction_table()
    {
        constexpr std::size_t n_src = ce_pow(2 * radius + 1, dim);
        LevelStencil<1 + n_src, dim> stencil{};
        stencil.level_shift.fill(-1);
        stencil.level_shift[0] = 0;
        stencil.offsets.fill(0);
        std::size_t k = 1;
        static_nested_loop<dim, -static_cast<int>(radius), static_cast<int>(radius) + 1>(
            [&](const auto& shift)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    stencil.offsets(k, d) = shift[d];
                }
                ++k;
            });
        return stencil_table(
            [](const auto& mesh, std::size_t level)
            {
                using mesh_id_t  = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                auto pred_ghosts = difference(mesh[mesh_id_t::all_cells][level],
                                              union_(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::proj_cells][level]));
                return intersection(pred_ghosts, mesh.subdomain(level), mesh[mesh_id_t::all_cells][level - 1]).on(level);
            },
            stencil);
    }

    // The arithmetic of predict_rows on one row of the prediction table: the
    // first cell of each run is the ghost, then the first coarse cell of each
    // source row, x/2 - radius. The table has checked that each source row is
    // in one interval of the reference mesh.
    template <std::size_t radius, class Field, std::size_t dim>
    SAMURAI_INLINE void predict_row(Field& field, const StencilRow<dim>& row, std::span<const std::size_t> pool)
    {
        static_assert(dim == Field::dim);
        constexpr std::size_t n_runs = 1 + ce_pow(2 * radius + 1, dim - 1);
        const auto starts            = run_starts(row, pool, n_runs);
        auto* data                   = field.data();
        const auto lo                = row.first[0];
        const auto hi                = lo + static_cast<std::ptrdiff_t>(row.len);
        std::array<std::ptrdiff_t, dim - 1> parity;
        for (std::size_t d = 0; d < dim - 1; ++d)
        {
            parity[d] = row.first[d + 1] & 1;
        }
        const listed_stencil_rows<2 * radius + 1, std::remove_reference_t<decltype(*data)>> stencil_rows{
            starts.data() + 1,
            data,
            (lo >> 1) - static_cast<std::ptrdiff_t>(radius)};
        predict_rows_from<1, radius, Field::n_comp, dim>(data, {starts[0]}, stencil_rows, lo, hi, {}, parity);
    }
}
