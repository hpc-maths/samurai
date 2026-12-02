// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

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
// (with_flux_rows). Two ways to record a table, with the same rows, each in its own header, which this one
// includes at its end:
// - from the intervals of the mesh, in 2D (FluxRowsKey::record_direct, flux_rows_direct_2d.hpp);
// - from the set expressions of interface.hpp, in any dimension (record_general, flux_rows_general.hpp).
// The first one gives up, for the whole direction, when the stencil or the mesh is
// not one it handles, and the second one records the direction.
// With MPI, the first one reads the interfaces inside the subdomain, and the second one adds the
// interfaces with each neighbour subdomain, right after those of the same level and kind, in the
// order of the iterators of interface.hpp.
namespace samurai::detail
{
    // Index of a cell that is not there: the side of a boundary interface without a cell.
    inline constexpr std::size_t no_flux_cell = std::numeric_limits<std::size_t>::max();

    // `len` consecutive interfaces. For the interface ii of the row, the stencil cell s is the
    // cell of storage index stencil[s] + ii, and the cell of side `side` receives its flux
    // (the side 1 receives its opposite) is the cell of index cell[side] + flux_row_step(mode[side], ii),
    // unless it is no_flux_cell.
    template <std::size_t S>
    struct FluxRow
    {
        std::size_t len;
        std::array<std::size_t, S> stencil; // storage index of each stencil cell, for the first interface
        std::array<std::size_t, 2> cell;    // receiving cell on side 0 and side 1, for the first interface
        std::array<double, 2> factor;       // h_face^(dim-1) / h_cell^dim, on each side
        double h;                           // length of the cells the flux is computed on
        std::array<std::uint8_t, 2> mode;   // how the receiving cell of a side moves along the row
    };

    // The step of the receiving cell at the interface ii of a row: mode 0, one cell per interface;
    // modes 1 and 2, one cell for two interfaces (a coarse cell at a level jump), the coarse cell
    // changing after an even, resp. odd, number of interfaces.
    constexpr std::size_t flux_row_step(std::uint8_t mode, std::size_t ii)
    {
        return mode == 0 ? ii : (mode == 1 ? (ii >> 1) : ((ii + 1) >> 1));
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

    // Which interfaces the set expressions record: all of them, or those of one level between this subdomain and its
    // MPI neighbours (the interfaces between cells of a level, or the level jumps l | l+1 with the fine cells after
    // the coarse ones or before). A rank that reads its own interfaces directly records these with the iterators.
    struct GeneralPart
    {
        enum class Kind
        {
            everything,
            same_level_neighbours,
            jump_neighbours
        };

        Kind kind         = Kind::everything;
        std::size_t level = 0;
        bool fine_after   = true;
    };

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
        std::size_t general_only;                 // 1 to record from the set expressions even when the mesh could be read directly
        std::array<std::size_t, S * dim> stencil; // offsets of the stencil cells, row by row, as two's complement

        int offset(std::size_t s, std::size_t k) const
        {
            return static_cast<int>(static_cast<std::ptrdiff_t>(stencil[s * dim + k]));
        }

        template <class Mesh, class Emit>
        void produce(const Mesh& mesh, Emit& emit) const
        {
            std::vector<entry_type> flux_rows;
            if (general_only != 0 || !record_direct(mesh, flux_rows))
            {
                flux_rows.clear();
                record_general(mesh, flux_rows);
            }
            for (const auto& flux_row : flux_rows)
            {
                emit(flux_row);
            }
        }

        // Fills `flux_rows` from the intervals of the mesh. Returns false, and `flux_rows` is then meaningless,
        // when the table cannot be read from the intervals.
        template <class Mesh>
        bool record_direct(const Mesh& mesh, std::vector<entry_type>& flux_rows) const;

        // Fills `flux_rows` from the set expressions of the interface iterators: all of them, or only the part given
        // (see GeneralPart).
        template <class Mesh>
        void record_general(const Mesh& mesh, std::vector<entry_type>& flux_rows, const GeneralPart& part = {}) const;
    };

    template <std::size_t S, std::size_t dim>
    FluxRowsKey<S, dim>
    make_flux_rows_key(std::size_t d, const StencilAnalyzer<S, dim>& stencil, bool include_boundary, bool general_only = false)
    {
        FluxRowsKey<S, dim> key{};
        key.d                = d;
        key.include_boundary = include_boundary ? 1 : 0;
        key.general_only     = general_only ? 1 : 0;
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

#include "flux_rows_direct_2d.hpp"
#include "flux_rows_general.hpp"
