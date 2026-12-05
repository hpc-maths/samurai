// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>

#include "../../../algorithm.hpp"
#include "../../../interface.hpp"
#include "../../../stencil.hpp"
#include "flux_h_factor.hpp"
#include "flux_rows.hpp"

// The recorder of the flux tables: the rows of any mesh, in any dimension, from the set expressions of the
// interface iterators of interface.hpp. See flux_rows.hpp for the rows and their key.
namespace samurai::detail
{
    template <std::size_t S, std::size_t dim>
    template <class Mesh, class Emit>
    void FluxRowsKey<S, dim>::produce(const Mesh& mesh, Emit& emit) const
    {
        using mesh_id_t = typename Mesh::mesh_id_t;
        using value_t   = typename Mesh::interval_t::value_t;

        Stencil<S, dim> offsets;
        for (std::size_t s = 0; s < S; ++s)
        {
            for (std::size_t k = 0; k < dim; ++k)
            {
                offsets(s, k) = offset(s, k);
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

        // The rows of the n consecutive interfaces whose first interface reads `stencil_cells`: one row if every cell they read
        // or receive is stored consecutively, one row per interface otherwise. `receiving[side]` points to the cell of that side
        // of the first interface, or is null for the side of a boundary interface without a cell, which receives nothing.
        auto append_rows = [&](std::size_t n,
                               const auto& stencil_cells,
                               const auto& receiving,
                               const std::array<ReceivingCellMode, 2>& mode,
                               double cell_length,
                               const std::array<double, 2>& contribution_factor)
        {
            if (n == 0)
            {
                return;
            }
            bool is_contiguous = true;
            for (std::size_t s = 0; s < S && is_contiguous; ++s)
            {
                is_contiguous = stored_consecutively(stencil_cells[s], n - 1);
            }
            for (std::size_t side = 0; side < 2 && is_contiguous; ++side)
            {
                is_contiguous = receiving[side] == nullptr || stored_consecutively(*receiving[side], flux_row_step(mode[side], n - 1));
            }

            entry_type row{};
            row.cell_length         = cell_length;
            row.contribution_factor = contribution_factor;
            row.interface_count     = is_contiguous ? n : 1;
            row.mode = is_contiguous ? mode : std::array{ReceivingCellMode::consecutive, ReceivingCellMode::consecutive};
            const std::size_t n_rows = is_contiguous ? 1 : n;
            for (std::size_t ii = 0; ii < n_rows; ++ii)
            {
                for (std::size_t s = 0; s < S; ++s)
                {
                    row.stencil[s] = index_at(stencil_cells[s], ii);
                }
                for (std::size_t side = 0; side < 2; ++side)
                {
                    row.receiving_cell[side] = receiving[side] == nullptr ? no_flux_cell
                                                                          : index_at(*receiving[side], flux_row_step(mode[side], ii));
                }
                emit(row);
            }
        };

        // The rows of the interfaces between two cells. `coarse_side` is the side of the coarse cell at a level jump, -1 if
        // there is none: it receives the fluxes of two interfaces.
        auto append_interior_rows = [&](auto& interface_it, auto& stencil_it, double h, double factor_0, double factor_1, int coarse_side)
        {
            const std::size_t n = stencil_it.interval().size();
            std::array mode{ReceivingCellMode::consecutive, ReceivingCellMode::consecutive};
            if (coarse_side >= 0 && n > 1)
            {
                mode[static_cast<std::size_t>(coarse_side)] = (stencil_it.interval().start & 1) == 0 ? ReceivingCellMode::coarse_even
                                                                                                    : ReceivingCellMode::coarse_odd;
            }
            const auto& cells = interface_it.cells();
            append_rows(n, stencil_it.cells(), std::array{&cells[0], &cells[1]}, mode, h, {factor_0, factor_1});
        };

        const auto levels = flux_levels(mesh);

        // Interfaces between cells of the same level
        for (std::size_t level = levels.min_level; level <= levels.max_level; ++level)
        {
            const double h = mesh.cell_length(level);
            const double f = flux_h_factor<dim>(h, h);
            for_each_interior_interface__same_level<Run::Sequential, Get::Intervals, true>(mesh,
                                                                                         level,
                                                                                         direction,
                                                                                         comput_stencil,
                                                                                         [&](auto& interface_it, auto& stencil_it)
                                                                                         {
                                                                                             append_interior_rows(interface_it,
                                                                                                                  stencil_it,
                                                                                                                  h,
                                                                                                                  f,
                                                                                                                  f,
                                                                                                                  -1);
                                                                                         });
        }

        // Level jumps (level -- level+1), the flux being computed at level+1
        for (std::size_t level = levels.min_level; level < levels.jump_max_level; ++level)
        {
            const double h_l    = mesh.cell_length(level);
            const double h_lp1  = mesh.cell_length(level + 1);
            const double h_face = h_lp1;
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
                    append_interior_rows(interface_it, stencil_it, h_face, flux_h_factor<dim>(h_face, h_l), flux_h_factor<dim>(h_face, h_lp1), 0);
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
                    append_interior_rows(interface_it, stencil_it, h_face, flux_h_factor<dim>(h_face, h_lp1), flux_h_factor<dim>(h_face, h_l), 1);
                });
        }

        // Boundary of the domain. A boundary interface has one cell, the first cell of the interface iterator, on `side` of the
        // interface (0 for the interfaces in the direction, 1 for those in the opposite direction): the other side has none.
        if (include_boundary == 0 || mesh.periodicity()[d])
        {
            return;
        }
        auto append_boundary_rows = [&](std::size_t level, std::size_t side, auto& interface_it, auto& stencil_it)
        {
            using cell_t   = std::remove_cvref_t<decltype(interface_it.cells()[0])>;
            const double h = mesh.cell_length(level);
            std::array<const cell_t*, 2> receiving{nullptr, nullptr};
            std::array<double, 2> contribution_factor{0., 0.};
            receiving[side]           = &interface_it.cells()[0];
            contribution_factor[side] = flux_h_factor<dim>(h, h);
            append_rows(stencil_it.interval().size(),
                        stencil_it.cells(),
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
}
