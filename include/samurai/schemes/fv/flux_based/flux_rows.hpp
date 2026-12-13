// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "../../../stencil.hpp"
#include "../../../tables/entry_table.hpp"
#include "flux_levels.hpp"

// Flux tables: for each direction of a mesh, the interfaces of a conservative
// flux-based scheme as runs of consecutive interfaces ("flux rows") given by
// storage indices, recorded once per mesh in its entry tables (see
// tables/entry_table.hpp) and read back by every evaluation of the scheme.
//
// A row is what the interface iterators of interface.hpp give for one interval
// of the set of interfaces. The rows come in the order of those iterators, which
// fixes the order in which the contributions reach a cell and thus the round-off.
//
// With the fluxes at finer levels, a row whose fine stencil values are predicted reads, instead of the stencil, the rows of
// the box of coarse cells that the prediction reads, kept in the pool of the table (FinerFluxRow, FinerFluxRowsKey): one
// table per setting.
//
// This header holds the row formats, the keys of the tables and the entry point that gives the rows of a mesh
// (with_flux_rows). A table is recorded from the set expressions of interface.hpp, in any dimension and with
// MPI neighbours (record_flux_rows, flux_rows_recorder.hpp, which this header includes at its end).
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
        std::array<std::size_t, S> stencil;        // storage index of each stencil cell, for the first interface
        std::array<std::size_t, 2> receiving_cell; // receiving cell on side 0 and side 1, for the first interface
        std::array<double, 2> contribution_factor; // h_face^(dim-1) / h_cell^dim, on each side
        double cell_length;                        // length of the cells the flux is computed on
        std::array<ReceivingCellMode, 2> mode;     // how the receiving cell of a side moves along the row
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
    // Fluxes at finer levels
    //////////////////////////////////////////////////////////////////////

    /**
     * A row of interfaces whose fluxes are computed `delta_l` levels finer, at the cell length `row.cell_length` of that
     * level, with contribution factors that take it into account. The stencil values of their fine fluxes are
     *   - with delta_l = 0, or when the fluxes at finer levels copy them (finer_level_values_copied): the values of the
     *     stencil cells `row.stencil`, as in a FluxRow, and `box_rows` is empty;
     *   - otherwise, predicted from a box of coarse cells (see FinerLevelBox): `box_rows` holds, in the pool of the table,
     *     the storage index of the first cell of each row of the box of the first interface, and the interface ii reads
     *     the cells ii further, as in a FluxRow. `row.stencil` is then unused, set to no_flux_cell.
     */
    template <std::size_t S>
    struct FinerFluxRow
    {
        FluxRow<S> row;
        PoolRange box_rows;
        std::size_t delta_l;
    };

    /**
     * Key of the table of the rows of a direction with fluxes at finer levels: the interfaces of `interfaces`, with their
     * fluxes computed `finer_level_flux` levels finer (the setting of the scheme, as two's complement). The prediction
     * radius of the mesh is a template parameter.
     */
    template <std::size_t S, std::size_t dim, std::size_t radius>
    struct FinerFluxRowsKey
    {
        using entry_type = FinerFluxRow<S>;

        FluxRowsKey<S, dim> interfaces;
        std::size_t finer_level_flux;

        int finer_levels() const
        {
            return static_cast<int>(static_cast<std::ptrdiff_t>(finer_level_flux));
        }

        // Emits the rows of `mesh` (flux_rows_recorder.hpp).
        template <class Mesh, class Emit>
        void produce(const Mesh& mesh, Emit& emit) const;
    };

    template <std::size_t radius, std::size_t S, std::size_t dim>
    FinerFluxRowsKey<S, dim, radius>
    make_finer_flux_rows_key(std::size_t d, const StencilAnalyzer<S, dim>& stencil, bool include_boundary, int finer_level_flux)
    {
        FinerFluxRowsKey<S, dim, radius> key{};
        key.interfaces       = make_flux_rows_key(d, stencil, include_boundary);
        key.finer_level_flux = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(finer_level_flux));
        return key;
    }

    //////////////////////////////////////////////////////////////////////
    // Access to the rows of a mesh
    //////////////////////////////////////////////////////////////////////

    // Calls `f(std::span<const entry_type> rows, std::span<const std::size_t> pool)` with the rows of `key` and the pool of
    // their table: those kept by the mesh when it keeps tables, those it records for the call otherwise.
    template <class Mesh, class Key, class Func>
    void with_flux_rows(const Mesh& mesh, const Key& key, Func&& f)
    {
        using entry_t = typename Key::entry_type;
        check_entry_table_key<Key>();
        if constexpr (has_entry_tables<Mesh>)
        {
            if (entry_tables_enabled())
            {
                const auto& kept = mesh.entry_tables().get(key, mesh);
                f(std::span<const entry_t>(kept.entries), std::span<const std::size_t>(kept.pool));
                return;
            }
        }
        const auto recorded = record_entries(mesh, key);
        f(std::span<const entry_t>(recorded.entries), std::span<const std::size_t>(recorded.pool));
    }
}

#include "flux_rows_recorder.hpp"
