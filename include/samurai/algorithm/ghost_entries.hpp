// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <type_traits>

#include "../numeric/prediction.hpp"
#include "../numeric/projection.hpp"
#include "../static_algorithm.hpp"
#include "../subset/node.hpp"
#include "../tables.hpp"

// The ghosts update_ghost_mr fills by field projection and by prediction, as
// stencil tables, and the kernels that fill them: those of projection_op_
// and of predict_rows.
namespace samurai::detail
{
    //////////////////////////////////////////////////////////////////////
    // Field projection
    //////////////////////////////////////////////////////////////////////

    // The ghosts at `level` filled with the mean of their children at
    // level + 1: s[0] is the ghost, then its children two by two, the cells
    // 2x and 2x + 1 of each row of children, the rows in the order of
    // static_nested_loop as projection_op_ reads them.
    template <std::size_t dim>
    auto field_projection_table()
    {
        constexpr std::size_t n_children = std::size_t{1} << dim;
        LevelStencil<1 + n_children, dim> stencil{};
        stencil.level_shift.fill(1);
        stencil.level_shift[0] = 0;
        stencil.offsets.fill(0);
        std::size_t k = 1;
        static_nested_loop<dim - 1, 0, 2>(
            [&](const auto& above)
            {
                for (int x = 0; x < 2; ++x)
                {
                    stencil.offsets(k, 0) = x;
                    for (std::size_t d = 1; d < dim; ++d)
                    {
                        stencil.offsets(k, d) = above[d - 1];
                    }
                    ++k;
                }
            });
        return stencil_table(
            [](const auto& mesh, std::size_t level)
            {
                using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                return intersection(mesh[mesh_id_t::reference][level + 1], mesh[mesh_id_t::proj_cells][level]).on(level);
            },
            stencil);
    }

    // The arithmetic of projection_op_: the mean of the children of s[0].
    template <class Field, std::size_t N>
    SAMURAI_INLINE void project_entry(Field& field, const StencilEntry<N, Field::dim>& s)
    {
        std::array<std::size_t, (N - 1) / 2> first_children;
        for (std::size_t r = 0; r < first_children.size(); ++r)
        {
            first_children[r] = s[1 + 2 * r].index;
        }
        project_cell<Field::dim>(field, s[0], field, first_children);
    }

    //////////////////////////////////////////////////////////////////////
    // Prediction
    //////////////////////////////////////////////////////////////////////

    // The ghosts at `level` predicted from level - 1: s[0] is the ghost, then
    // the first coarse column of each source row around its parent, x0 = x/2 - radius,
    // the last direction changing slowest as predict_rows reads them. The
    // prediction is a row kernel: it reads the rows the table keeps, through
    // for_each_table_entry, instead of one entry per cell.
    template <std::size_t dim, std::size_t radius>
    auto prediction_table()
    {
        constexpr std::size_t n_src = ce_pow(2 * radius + 1, dim - 1);
        LevelStencil<1 + n_src, dim> stencil{};
        stencil.level_shift.fill(-1);
        stencil.level_shift[0] = 0;
        stencil.offsets.fill(0);
        std::size_t k = 1;
        static_nested_loop<dim - 1, -static_cast<int>(radius), static_cast<int>(radius) + 1>(
            [&](const auto& shift)
            {
                stencil.offsets(k, 0) = -static_cast<int>(radius);
                for (std::size_t d = 1; d < dim; ++d)
                {
                    stencil.offsets(k, d) = shift[d - 1];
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

    // The arithmetic of predict_rows on one row of the prediction table, at `level`.
    template <std::size_t radius, class Field, class Row>
    SAMURAI_INLINE void predict_row(Field& field, [[maybe_unused]] std::size_t level, const Row& row)
    {
        constexpr std::size_t dim = Field::dim;
        auto* data                = field.data();
        const auto lo             = row.first[0];
        const auto hi             = lo + static_cast<std::ptrdiff_t>(row.len);
        std::array<std::ptrdiff_t, dim - 1> parity;
        for (std::size_t d = 0; d < dim - 1; ++d)
        {
            parity[d] = row.first[d + 1] & 1;
        }
#ifndef NDEBUG
        // every coarse cell the prediction reads is in the reference mesh, each source row in one interval
        {
            using mesh_id_t = typename Field::mesh_t::mesh_id_t;
            using value_t   = typename Field::mesh_t::interval_t::value_t;
            const auto& lca = field.mesh()[mesh_id_t::reference][level - 1];
            const auto r    = static_cast<std::ptrdiff_t>(radius);
            std::size_t j   = 1;
            static_nested_loop<dim - 1, -static_cast<int>(radius), static_cast<int>(radius) + 1>(
                [&](const auto& shift)
                {
                    xt::xtensor_fixed<value_t, xt::xshape<dim>> coarse;
                    coarse[0] = static_cast<value_t>((lo >> 1) - r);
                    for (std::size_t d = 1; d < dim; ++d)
                    {
                        coarse[d] = static_cast<value_t>((row.first[d] >> 1) + shift[d - 1]);
                    }
                    const auto position = find(lca, coarse);
                    assert(position >= 0 && "prediction: a cell of the stencil is missing");
                    const auto& interval = lca[0][static_cast<std::size_t>(position)];
                    assert(interval.contains(static_cast<value_t>(((hi - 1) >> 1) + r))
                           && "prediction: a row of the stencil is not contiguous");
                    assert(static_cast<std::size_t>(interval.index + coarse[0]) == row.at[j] && "prediction: wrong first coarse cell");
                    ++j;
                });
        }
#endif
        const listed_stencil_rows<2 * radius + 1, std::remove_reference_t<decltype(*data)>> stencil_rows{
            row.at.data() + 1,
            data,
            (lo >> 1) - static_cast<std::ptrdiff_t>(radius)};
        predict_rows_from<1, radius, Field::n_comp, dim>(data, {row.at[0]}, stencil_rows, lo, hi, {}, parity);
    }

    //////////////////////////////////////////////////////////////////////
    // Recording ahead
    //////////////////////////////////////////////////////////////////////

    // Adds to `recording` the tables that update_ghost_mr asks the mesh for: the field projection
    // tables of the levels 0 to max_level - 1 and the prediction tables of the levels 1 to
    // max_level, with the number of intervals their set expression traverses as weight.
    template <std::size_t dim, std::size_t radius, class Mesh>
    void add_ghost_tables(TableRecording<Mesh>& recording, const Mesh& mesh)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        const auto projected_ghosts = field_projection_table<dim>();
        const auto predicted_ghosts = prediction_table<dim, radius>();
        for (std::size_t level = mesh.max_level(); level > 0; --level)
        {
            recording.add(projected_ghosts(level - 1), mesh[mesh_id_t::proj_cells][level - 1].nb_intervals());
            recording.add(predicted_ghosts(level), mesh[mesh_id_t::all_cells][level].nb_intervals());
        }
    }
}
