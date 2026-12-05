// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "../../../stencil.hpp"
#include "../../../tables/entry_table.hpp"

// Flux tables: for each direction of a mesh, the interfaces of a conservative
// flux-based scheme as runs of consecutive interfaces ("flux rows") given by
// storage indices, recorded once per mesh in its entry tables (see
// tables/entry_table.hpp) and read back by every evaluation of the scheme.
//
// A row is what the interface iterators of interface.hpp give for one interval
// of the set of interfaces. The rows come in the order of those iterators, which
// fixes the order in which the contributions reach a cell and thus the round-off.
//
// This header holds the row format, the key of a table and the entry point that gives the rows of a mesh
// (with_flux_rows). A table is recorded from the set expressions of interface.hpp, in any dimension and with
// MPI neighbours (FluxRowsKey::produce, flux_rows_recorder.hpp, which this header includes at its end).
namespace samurai::detail
{
    // Index of a cell that is not there: the side of a boundary interface without a cell.
    inline constexpr std::size_t no_flux_cell = std::numeric_limits<std::size_t>::max();

    // How the cell that receives the flux of one side of the interfaces of a row moves along the row.
    enum class ReceivingCellMode : std::uint8_t
    {
        consecutive, // one cell per interface
        coarse_even, // one coarse cell for two interfaces (a level jump), changing after an even number of interfaces
        coarse_odd   // the same, changing after an odd number of interfaces
    };

    // `interface_count` consecutive interfaces. For the interface ii of the row, the stencil cell s is the cell of storage index
    // stencil[s] + ii, and the cell that receives the flux of side `side` (the side 1 receives its opposite) is the cell of index
    // receiving_cell[side] + flux_row_step(mode[side], ii), unless it is no_flux_cell.
    template <std::size_t S>
    struct FluxRow
    {
        std::size_t interface_count;
        std::array<std::size_t, S> stencil;            // storage index of each stencil cell, for the first interface
        std::array<std::size_t, 2> receiving_cell;     // receiving cell on side 0 and side 1, for the first interface
        std::array<double, 2> contribution_factor;     // h_face^(dim-1) / h_cell^dim, on each side
        double cell_length;                            // length of the cells the flux is computed on
        std::array<ReceivingCellMode, 2> mode;         // how the receiving cell of a side moves along the row
    };

    // The offset of the receiving cell at the interface ii of a row, from the receiving cell of its first interface.
    constexpr std::size_t flux_row_step(ReceivingCellMode mode, std::size_t ii)
    {
        switch (mode)
        {
            case ReceivingCellMode::coarse_even:
                return ii >> 1;
            case ReceivingCellMode::coarse_odd:
                return (ii + 1) >> 1;
            case ReceivingCellMode::consecutive:
                break;
        }
        return ii;
    }

    // The levels the interfaces of a subdomain lie on. The neighbour subdomain may have a finer or a
    // coarser level than the current one, so the interfaces reach one level below and one above.
    struct FluxLevels
    {
        std::size_t min_level;
        std::size_t max_level;      // last level of the interfaces between cells of the same level
        std::size_t jump_max_level; // the level jumps l | l+1 are those with l < jump_max_level
    };

    template <class Mesh>
    FluxLevels flux_levels(const Mesh& mesh)
    {
        using mesh_id_t   = typename Mesh::mesh_id_t;
        const auto& cells = mesh[mesh_id_t::cells];

        FluxLevels levels{};
        levels.min_level = std::max(mesh.min_level(), cells.min_level() - 1);
        levels.max_level = std::min(mesh.max_level(), cells.max_level() + 1);
#ifdef SAMURAI_WITH_MPI
        // A jump may occur with a neighbour subdomain: check that max_level + 1 is reached.
        // There is no jump above the max_level of the mesh.
        levels.jump_max_level = std::min(levels.max_level + 1, mesh.max_level());
#else
        levels.jump_max_level = levels.max_level;
#endif
        return levels;
    }

    /**
     * Key of the table of the flux rows of a direction: the table is a cache of the mesh, so the key
     * holds what the rows depend on besides the mesh. All its members are of one integer type.
     */
    template <std::size_t S, std::size_t dim>
    struct FluxRowsKey
    {
        using entry_type = FluxRow<S>;

        std::size_t d;                            // direction
        std::size_t include_boundary;             // 1 if the interfaces of the domain boundary are included
        std::array<std::size_t, S * dim> stencil; // offsets of the stencil cells, row by row, as two's complement

        int offset(std::size_t s, std::size_t k) const
        {
            return static_cast<int>(static_cast<std::ptrdiff_t>(stencil[s * dim + k]));
        }

        // Emits the rows of `mesh`, from the set expressions of the interface iterators (flux_rows_recorder.hpp).
        template <class Mesh, class Emit>
        void produce(const Mesh& mesh, Emit& emit) const;
    };

    template <std::size_t S, std::size_t dim>
    FluxRowsKey<S, dim> make_flux_rows_key(std::size_t d, const StencilAnalyzer<S, dim>& stencil, bool include_boundary)
    {
        FluxRowsKey<S, dim> key{};
        key.d                = d;
        key.include_boundary = include_boundary ? 1 : 0;
        for (std::size_t s = 0; s < S; ++s)
        {
            for (std::size_t k = 0; k < dim; ++k)
            {
                key.stencil[s * dim + k] = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(stencil.stencil(s, k)));
            }
        }
        return key;
    }

    //////////////////////////////////////////////////////////////////////
    // Access to the rows of a mesh
    //////////////////////////////////////////////////////////////////////

    // Calls `f(std::span<const FluxRow<S>>)` with the rows of `key`: those kept by the mesh when it keeps
    // tables, those it records for the call otherwise.
    template <class Mesh, class Key, class Func>
    void with_flux_rows(const Mesh& mesh, const Key& key, Func&& f)
    {
        check_entry_table_key<Key>();
        if constexpr (has_entry_tables<Mesh>)
        {
            if (entry_tables_enabled())
            {
                const auto& kept = mesh.entry_tables().get(key, mesh);
                f(std::span<const typename Key::entry_type>(kept.entries));
                return;
            }
        }
        const auto recorded = record_entries(mesh, key);
        f(std::span<const typename Key::entry_type>(recorded.entries));
    }
}

#include "flux_rows_recorder.hpp"
