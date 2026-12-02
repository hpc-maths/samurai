// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../algorithm.hpp"
#include "../../../interface.hpp"
#include "../../../stencil.hpp"
#include "flux_h_factor.hpp"
#include "flux_rows.hpp"

// The general recorder of the flux tables: the rows of any mesh, in any dimension, from the set expressions of the
// interface iterators of interface.hpp. See flux_rows.hpp for the rows and their key.
namespace samurai::detail
{
    template <std::size_t S, std::size_t dim>
    template <class Mesh>
    void FluxRowsKey<S, dim>::record_general(const Mesh& mesh, std::vector<entry_type>& flux_rows, const GeneralPart& part) const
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

        // Whether the n cells that start at `cell` along x, `step` cells apart in total, are stored one after the other
        auto stored_consecutively = [&](const auto& cell, std::size_t last_step)
        {
            if (last_step == 0)
            {
                return true;
            }
            auto indices = cell.indices;
            indices[0] += static_cast<value_t>(last_step);
            const auto& lca = reference[cell.level];
            const auto at   = find(lca, indices);
            return at >= 0
                && static_cast<std::size_t>(lca[0][static_cast<std::size_t>(at)].index + indices[0])
                       == static_cast<std::size_t>(cell.index) + last_step;
        };
        // The index of the cell that is `step` cells after `cell` along x
        auto index_at = [&](const auto& cell, std::size_t step)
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
                throw std::runtime_error("The flux table of a scheme needs a cell that is not in the mesh.");
            }
            return static_cast<std::size_t>(lca[0][static_cast<std::size_t>(at)].index + indices[0]);
        };

        // One row per interval of the iterators, or one per interface when a run of cells is not stored consecutively.
        // `coarse_side` is the side of the interface of the coarse cell at a level jump, -1 if there is none.
        auto add_rows = [&](auto& interface_it, auto& stencil_it, double h, double factor_0, double factor_1, int coarse_side)
        {
            const std::size_t n = stencil_it.interval().size();
            if (n == 0)
            {
                return;
            }
            const auto& stencil_cells   = stencil_it.cells();
            const auto& interface_cells = interface_it.cells();

            std::array<std::uint8_t, 2> mode{0, 0};
            if (coarse_side >= 0 && n > 1)
            {
                mode[static_cast<std::size_t>(coarse_side)] = (stencil_it.interval().start & 1) == 0 ? 1 : 2;
            }

            bool whole = true;
            for (std::size_t s = 0; s < S && whole; ++s)
            {
                whole = stored_consecutively(stencil_cells[s], n - 1);
            }
            for (std::size_t side = 0; side < 2 && whole; ++side)
            {
                whole = stored_consecutively(interface_cells[side], flux_row_step(mode[side], n - 1));
            }

            entry_type new_row{};
            new_row.h      = h;
            new_row.factor = {factor_0, factor_1};
            if (whole)
            {
                new_row.len  = n;
                new_row.mode = mode;
                for (std::size_t s = 0; s < S; ++s)
                {
                    new_row.stencil[s] = static_cast<std::size_t>(stencil_cells[s].index);
                }
                new_row.cell = {static_cast<std::size_t>(interface_cells[0].index), static_cast<std::size_t>(interface_cells[1].index)};
                flux_rows.push_back(new_row);
                return;
            }
            new_row.len  = 1;
            new_row.mode = {0, 0};
            for (std::size_t ii = 0; ii < n; ++ii)
            {
                for (std::size_t s = 0; s < S; ++s)
                {
                    new_row.stencil[s] = index_at(stencil_cells[s], ii);
                }
                for (std::size_t side = 0; side < 2; ++side)
                {
                    new_row.cell[side] = index_at(interface_cells[side], flux_row_step(mode[side], ii));
                }
                flux_rows.push_back(new_row);
            }
        };

        const auto levels = flux_levels(mesh);

        // Interfaces between cells of the same level of `level`, of one scope
        auto same_level = [&](std::size_t level, auto scope)
        {
            const double h = mesh.cell_length(level);
            const double f = flux_h_factor<dim>(h, h);
            for_each_interior_interface__same_level<Run::Sequential, Get::Intervals, true, decltype(scope)::value>(
                mesh,
                level,
                direction,
                comput_stencil,
                [&](auto& interface_it, auto& stencil_it)
                {
                    add_rows(interface_it, stencil_it, h, f, f, -1);
                });
        };

        // Level jumps (level -- level+1), the flux being computed at level+1
        auto jumps = [&](std::size_t level, bool fine_after, auto scope)
        {
            const double h_l    = mesh.cell_length(level);
            const double h_lp1  = mesh.cell_length(level + 1);
            const double h_face = h_lp1;
            if (fine_after)
            {
                //         |__|   l+1
                //    |____|      l
                //    --------->
                for_each_interior_interface__level_jump_direction<Run::Sequential, Get::Intervals, true, decltype(scope)::value>(
                    mesh,
                    level,
                    direction,
                    comput_stencil,
                    [&](auto& interface_it, auto& stencil_it)
                    {
                        add_rows(interface_it, stencil_it, h_face, flux_h_factor<dim>(h_face, h_l), flux_h_factor<dim>(h_face, h_lp1), 0);
                    });
            }
            else
            {
                //    |__|        l+1
                //       |____|   l
                //    --------->
                for_each_interior_interface__level_jump_opposite_direction<Run::Sequential, Get::Intervals, true, decltype(scope)::value>(
                    mesh,
                    level,
                    direction,
                    comput_stencil,
                    [&](auto& interface_it, auto& stencil_it)
                    {
                        add_rows(interface_it, stencil_it, h_face, flux_h_factor<dim>(h_face, h_lp1), flux_h_factor<dim>(h_face, h_l), 1);
                    });
            }
        };

        constexpr auto all_interfaces = std::integral_constant<InterfaceScope, InterfaceScope::all>{};
        constexpr auto neighbours     = std::integral_constant<InterfaceScope, InterfaceScope::neighbours>{};

        if (part.kind == GeneralPart::Kind::same_level_neighbours)
        {
            same_level(part.level, neighbours);
            return;
        }
        if (part.kind == GeneralPart::Kind::jump_neighbours)
        {
            jumps(part.level, part.fine_after, neighbours);
            return;
        }

        for (std::size_t level = levels.min_level; level <= levels.max_level; ++level)
        {
            same_level(level, all_interfaces);
        }
        for (std::size_t level = levels.min_level; level < levels.jump_max_level; ++level)
        {
            jumps(level, true, all_interfaces);
            jumps(level, false, all_interfaces);
        }

        // Boundary of the domain. A boundary interface has one cell, on `side` of the interface (0 for the interfaces in the
        // direction, 1 for those in the opposite direction): the other side receives nothing.
        auto add_boundary_rows = [&](std::size_t level, std::size_t side, auto for_each_boundary_interface)
        {
            const double h = mesh.cell_length(level);
            const double f = flux_h_factor<dim>(h, h);

            for_each_boundary_interface(mesh,
                                        level,
                                        direction,
                                        comput_stencil,
                                        [&](auto& interface_it, auto& stencil_it)
                                        {
                                            // Only the first interface cell is a cell of the mesh
                                            const std::size_t n = stencil_it.interval().size();
                                            if (n == 0)
                                            {
                                                return;
                                            }
                                            const auto& stencil_cells = stencil_it.cells();
                                            const auto& cell          = interface_it.cells()[0];
                                            entry_type new_row{};
                                            new_row.h            = h;
                                            new_row.factor[side] = f;
                                            new_row.mode         = {0, 0};
                                            bool whole           = stored_consecutively(cell, n - 1);
                                            for (std::size_t s = 0; s < S && whole; ++s)
                                            {
                                                whole = stored_consecutively(stencil_cells[s], n - 1);
                                            }
                                            new_row.len = whole ? n : 1;
                                            new_row.cell.fill(no_flux_cell);
                                            new_row.cell[side] = static_cast<std::size_t>(cell.index);
                                            for (std::size_t s = 0; s < S; ++s)
                                            {
                                                new_row.stencil[s] = static_cast<std::size_t>(stencil_cells[s].index);
                                            }
                                            if (whole)
                                            {
                                                flux_rows.push_back(new_row);
                                                return;
                                            }
                                            for (std::size_t ii = 0; ii < n; ++ii)
                                            {
                                                new_row.cell[side] = index_at(cell, ii);
                                                for (std::size_t s = 0; s < S; ++s)
                                                {
                                                    new_row.stencil[s] = index_at(stencil_cells[s], ii);
                                                }
                                                flux_rows.push_back(new_row);
                                            }
                                        });
        };

        if (include_boundary != 0 && !mesh.periodicity()[d])
        {
            for_each_level(mesh,
                           [&](std::size_t level)
                           {
                               add_boundary_rows(level,
                                                 0,
                                                 [](auto&&... arguments)
                                                 {
                                                     for_each_boundary_interface__direction<Run::Sequential, Get::Intervals>(
                                                         std::forward<decltype(arguments)>(arguments)...);
                                                 });
                               add_boundary_rows(level,
                                                 1,
                                                 [](auto&&... arguments)
                                                 {
                                                     for_each_boundary_interface__opposite_direction<Run::Sequential, Get::Intervals>(
                                                         std::forward<decltype(arguments)>(arguments)...);
                                                 });
                           });
        }
    }
}
