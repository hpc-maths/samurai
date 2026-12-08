// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../../../algorithm.hpp"
#include "../../../interface.hpp"
#include "../../../stencil.hpp"
#include "finer_level_prediction.hpp"
#include "flux_h_factor.hpp"
#include "flux_rows.hpp"

// The recorder of the flux tables: the rows of any mesh, in any dimension, from the set expressions of the
// interface iterators of interface.hpp. See flux_rows.hpp for the rows and their keys.
namespace samurai::detail
{
    /**
     * Emits `emit_row(row, delta_l, box_rows)` for the rows of the interfaces of `key` on `mesh`, a FluxRow<S> each. The fluxes
     * of the interior interfaces of level l are computed delta_l = finer_level_delta(l, finer_level_flux, max_level) levels
     * finer. A row reads the cells of its stencil, and `box_rows` is empty, unless delta_l > 0 and `boxes` is not empty: it
     * then reads the rows of the coarse box of boxes[delta_l] (see FinerLevelBox), `box_rows` holds the first cell of each
     * of them and its stencil is unused. `boxes` holds a box per delta_l when the fine stencil values are predicted, and is
     * empty when they are not (no fluxes at finer levels, or copied values). The boundary interfaces are computed at their
     * level, as the traversal of the interfaces does.
     */
    template <std::size_t S, std::size_t dim, class Mesh, class Box, class EmitRow>
    void
    record_flux_rows(const Mesh& mesh, const FluxRowsKey<S, dim>& key, int finer_level_flux, const std::vector<Box>& boxes, EmitRow&& emit_row)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;
        using value_t   = typename Mesh::interval_t::value_t;
        using cell_t    = Cell<dim, typename Mesh::interval_t>;

        const std::size_t d = key.d;
        Stencil<S, dim> offsets;
        for (std::size_t s = 0; s < S; ++s)
        {
            for (std::size_t k = 0; k < dim; ++k)
            {
                offsets(s, k) = key.offset(s, k);
            }
        }
        const StencilAnalyzer<S, dim> comput_stencil(offsets);
        DirectionVector<dim> direction;
        direction.fill(0);
        direction[d] = 1;

        const auto& reference = mesh[mesh_id_t::reference];

        // The storage index of the cell that is `step` cells after `cell` along x, if the mesh has it
        auto index_after = [&](const auto& cell, std::size_t step) -> std::optional<std::size_t>
        {
            if (step == 0)
            {
                return static_cast<std::size_t>(cell.index);
            }
            auto indices = cell.indices;
            indices[0] += static_cast<value_t>(step);
            const auto& lca = reference[cell.level];
            const auto at   = find(lca, indices);
            if (at < 0)
            {
                return std::nullopt;
            }
            return static_cast<std::size_t>(lca[0][static_cast<std::size_t>(at)].index + indices[0]);
        };
        // Whether the cells from `cell` to the one `last_step` cells after it along x are stored one after the other
        auto stored_consecutively = [&](const auto& cell, std::size_t last_step)
        {
            const auto last = index_after(cell, last_step);
            return last && *last == static_cast<std::size_t>(cell.index) + last_step;
        };
        auto index_at = [&](const auto& cell, std::size_t step)
        {
            const auto index = index_after(cell, step);
            if (!index)
            {
                throw std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.");
            }
            return *index;
        };

        // The first cell of each row of the coarse box `box` read by the first interface of a row, from the cells of its stencil
        std::vector<cell_t> box_row_cells;
        auto find_box_row_cells = [&](const auto& box, const auto& stencil_cells) -> const std::vector<cell_t>&
        {
            const auto& right = stencil_cells[S / 2];
            const auto& lca   = reference[right.level];
            box_row_cells.resize(box.box_rows());
            for (std::size_t i_row = 0; i_row < box.box_rows(); ++i_row)
            {
                cell_t& cell = box_row_cells[i_row];
                cell         = right;
                for (std::size_t k = 0, rest = i_row; k < dim; ++k)
                {
                    cell.indices[k] += static_cast<value_t>(box.box_offset()[k]);
                    if (k > 0)
                    {
                        cell.indices[k] += static_cast<value_t>(rest % box.box_shape()[k]);
                        rest /= box.box_shape()[k];
                    }
                }
                const auto at = find(lca, cell.indices);
                if (at < 0)
                {
                    throw std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.");
                }
                cell.index = lca[0][static_cast<std::size_t>(at)].index + cell.indices[0];
            }
            return box_row_cells;
        };

        // The rows of the n consecutive interfaces whose first interface reads the cells of `read`, each followed along x by
        // `extent` more cells: one row if every cell they read or receive is stored consecutively, one row per interface
        // otherwise. The cells read are the stencil of the row, or the first cells of the rows of its box (`reads_box`).
        // `receiving[side]` points to the cell of that side of the first interface, or is null for the side of a boundary
        // interface without a cell, which receives nothing.
        std::vector<std::size_t> box_rows;
        auto append_rows = [&](std::size_t n,
                               std::size_t delta_l,
                               const auto& read,
                               bool reads_box,
                               std::size_t extent,
                               const auto& receiving,
                               const std::array<ReceivingCellMode, 2>& mode,
                               double cell_length,
                               const std::array<double, 2>& contribution_factor)
        {
            if (n == 0)
            {
                return;
            }
            const std::size_t count = reads_box ? read.size() : S;
            bool is_contiguous      = true;
            for (std::size_t s = 0; s < count && is_contiguous; ++s)
            {
                is_contiguous = stored_consecutively(read[s], n - 1 + extent);
            }
            for (std::size_t side = 0; side < 2 && is_contiguous; ++side)
            {
                is_contiguous = receiving[side] == nullptr || stored_consecutively(*receiving[side], flux_row_step(mode[side], n - 1));
            }

            FluxRow<S> row{};
            if (reads_box)
            {
                row.stencil.fill(no_flux_cell); // unused
            }
            box_rows.resize(reads_box ? count : 0);
            row.cell_length          = cell_length;
            row.contribution_factor  = contribution_factor;
            row.interface_count      = is_contiguous ? n : 1;
            row.mode                 = is_contiguous ? mode : std::array{ReceivingCellMode::consecutive, ReceivingCellMode::consecutive};
            const std::size_t n_rows = is_contiguous ? 1 : n;
            for (std::size_t ii = 0; ii < n_rows; ++ii)
            {
                for (std::size_t s = 0; s < count; ++s)
                {
                    const std::size_t index                    = index_at(read[s], ii);
                    (reads_box ? box_rows[s] : row.stencil[s]) = index;
                    // The extent of a cell is read from consecutive storage indices.
                    if (!is_contiguous && extent > 0 && index_after(read[s], ii + extent) != index + extent)
                    {
                        throw std::runtime_error("The flux table of a scheme needs a row of cells that is not stored consecutively.");
                    }
                }
                for (std::size_t side = 0; side < 2; ++side)
                {
                    row.receiving_cell[side] = receiving[side] == nullptr ? no_flux_cell
                                                                          : index_at(*receiving[side], flux_row_step(mode[side], ii));
                }
                emit_row(row, delta_l, std::span<const std::size_t>(box_rows));
            }
        };

        // The rows of the interfaces between two cells, of the level `level` of the stencil cells. `coarse_side` is the side of
        // the coarse cell at a level jump, -1 if there is none: it receives the fluxes of two interfaces.
        auto append_interior_rows = [&](std::size_t level, auto& interface_it, auto& stencil_it, double h_0, double h_1, int coarse_side)
        {
            const std::size_t n       = stencil_it.interval().size();
            const std::size_t delta_l = finer_level_delta(level, finer_level_flux, mesh.max_level());
            const double h_face       = mesh.cell_length(level + delta_l);
            std::array mode{ReceivingCellMode::consecutive, ReceivingCellMode::consecutive};
            if (coarse_side >= 0 && n > 1)
            {
                mode[static_cast<std::size_t>(coarse_side)] = (stencil_it.interval().start & 1) == 0 ? ReceivingCellMode::coarse_even
                                                                                                     : ReceivingCellMode::coarse_odd;
            }
            const auto& cells = interface_it.cells();
            const std::array receiving{&cells[0], &cells[1]};
            const std::array contribution_factor{flux_h_factor<dim>(h_face, h_0), flux_h_factor<dim>(h_face, h_1)};
            if (delta_l == 0 || boxes.empty())
            {
                append_rows(n, delta_l, stencil_it.cells(), false, 0, receiving, mode, h_face, contribution_factor);
            }
            else
            {
                const auto& box = boxes[delta_l];
                append_rows(n,
                            delta_l,
                            find_box_row_cells(box, stencil_it.cells()),
                            true,
                            box.box_shape()[0] - 1,
                            receiving,
                            mode,
                            h_face,
                            contribution_factor);
            }
        };

        const auto levels = flux_levels(mesh);

        // Interfaces between cells of the same level
        for (std::size_t level = levels.min_level; level <= levels.max_level; ++level)
        {
            const double h = mesh.cell_length(level);
            for_each_interior_interface__same_level<Run::Sequential, Get::Intervals, true>(
                mesh,
                level,
                direction,
                comput_stencil,
                [&](auto& interface_it, auto& stencil_it)
                {
                    append_interior_rows(level, interface_it, stencil_it, h, h, -1);
                });
        }

        // Level jumps (level -- level+1), the flux being computed from the stencil at level+1
        for (std::size_t level = levels.min_level; level < levels.jump_max_level; ++level)
        {
            const double h_l   = mesh.cell_length(level);
            const double h_lp1 = mesh.cell_length(level + 1);
            //         |__|   l+1
            //    |____|      l
            //    --------->
            for_each_interior_interface__level_jump_direction<Run::Sequential, Get::Intervals, true>(
                mesh,
                level,
                direction,
                comput_stencil,
                [&](auto& interface_it, auto& stencil_it)
                {
                    append_interior_rows(level + 1, interface_it, stencil_it, h_l, h_lp1, 0);
                });
            //    |__|        l+1
            //       |____|   l
            //    --------->
            for_each_interior_interface__level_jump_opposite_direction<Run::Sequential, Get::Intervals, true>(
                mesh,
                level,
                direction,
                comput_stencil,
                [&](auto& interface_it, auto& stencil_it)
                {
                    append_interior_rows(level + 1, interface_it, stencil_it, h_lp1, h_l, 1);
                });
        }

        // Boundary of the domain. A boundary interface has one cell, the first cell of the interface iterator, on `side` of the
        // interface (0 for the interfaces in the direction, 1 for those in the opposite direction): the other side has none.
        if (key.include_boundary == 0 || mesh.periodicity()[d])
        {
            return;
        }
        auto append_boundary_rows = [&](std::size_t level, std::size_t side, auto& interface_it, auto& stencil_it)
        {
            const double h = mesh.cell_length(level);
            std::array<const cell_t*, 2> receiving{nullptr, nullptr};
            std::array<double, 2> contribution_factor{0., 0.};
            receiving[side]           = &interface_it.cells()[0];
            contribution_factor[side] = flux_h_factor<dim>(h, h);
            append_rows(stencil_it.interval().size(),
                        0,
                        stencil_it.cells(),
                        false,
                        0,
                        receiving,
                        {ReceivingCellMode::consecutive, ReceivingCellMode::consecutive},
                        h,
                        contribution_factor);
        };
        for_each_level(mesh,
                       [&](std::size_t level)
                       {
                           for_each_boundary_interface__direction<Run::Sequential, Get::Intervals>(
                               mesh,
                               level,
                               direction,
                               comput_stencil,
                               [&](auto& interface_it, auto& stencil_it)
                               {
                                   append_boundary_rows(level, 0, interface_it, stencil_it);
                               });
                           for_each_boundary_interface__opposite_direction<Run::Sequential, Get::Intervals>(
                               mesh,
                               level,
                               direction,
                               comput_stencil,
                               [&](auto& interface_it, auto& stencil_it)
                               {
                                   append_boundary_rows(level, 1, interface_it, stencil_it);
                               });
                       });
    }

    template <std::size_t S, std::size_t dim>
    template <class Mesh, class Emit>
    void FluxRowsKey<S, dim>::produce(const Mesh& mesh, Emit& emit) const
    {
        // No fluxes at finer levels: no box.
        const std::vector<FinerLevelBox<dim, 2, 0>> no_box;
        record_flux_rows(mesh,
                         *this,
                         0,
                         no_box,
                         [&](const entry_type& row, std::size_t, std::span<const std::size_t>)
                         {
                             emit(row);
                         });
    }

    template <std::size_t S, std::size_t dim, std::size_t radius>
    template <class Mesh, class Emit>
    void FinerFluxRowsKey<S, dim, radius>::produce(const Mesh& mesh, Emit& emit) const
    {
        // The boxes of the delta_l the mesh reaches, when the fine stencil values are predicted: their geometry only, the
        // coefficients of the prediction are not needed to record the rows.
        std::vector<FinerLevelBox<dim, S, radius>> boxes;
        if constexpr (!finer_level_values_copied<S, radius>)
        {
            boxes = finer_level_items<FinerLevelBox<dim, S, radius>>(interfaces.d, finer_level_max_delta(mesh, finer_levels()));
        }
        record_flux_rows(mesh,
                         interfaces,
                         finer_levels(),
                         boxes,
                         [&](const FluxRow<S>& row, std::size_t delta_l, std::span<const std::size_t> box_rows)
                         {
                             PoolRange range{.first = 0, .count = 0};
                             if (!box_rows.empty())
                             {
                                 range = emit.new_range();
                                 for (const auto index : box_rows)
                                 {
                                     emit.add(range, index);
                                 }
                             }
                             emit(entry_type{row, range, delta_l});
                         });
    }
}
