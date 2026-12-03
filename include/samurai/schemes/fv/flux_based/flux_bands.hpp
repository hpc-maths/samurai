// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "../../../thread_blocks.hpp"
#include "flux_rows.hpp"

// The loop over the rows of a flux table, run by several threads, with a result that is the one of
// the sequential loop to the last bit, whatever the number of threads.
//
// A cell receives the contributions of several interfaces, and the round-off depends on the order in
// which they are added: the order of the rows of the table. So the rows are not shared out between the
// threads, which would make two threads add to the same cell, in an order that varies from one run to
// the next. The threads share out the *cells* instead: the storage indices [0, n_cells) are cut in
// bands, a band is run by one thread, and it adds a contribution to a cell of its band only. A band
// visits the interfaces that touch one of its cells in the order of the table, so each cell receives
// its contributions in the sequential order. The flux of an interface between two bands is computed
// by both, which is a small part of the interfaces when a band holds many cells.
//
// What a band has to visit is found in two passes over the rows, each by chunks of rows run by all the
// threads: the first counts the pieces of rows (segments) that fall in each band, the second writes
// them at their place, band after band, the chunks of rows in order. A band then reads a list of
// segments in the order of the table. Nothing is kept from one call to the next except the memory of
// the lists, which belongs to the calling thread.
namespace samurai::detail
{
    /// A run of consecutive interfaces [first, last) of the row `row` of a table.
    struct FluxSegment
    {
        std::size_t row;
        std::size_t first;
        std::size_t last;
    };

    /// The smallest interface index ii of a row such that flux_row_step(mode, ii) >= k.
    constexpr std::size_t flux_row_first_interface(std::uint8_t mode, std::size_t k)
    {
        if (k == 0)
        {
            return 0;
        }
        return mode == 0 ? k : (mode == 1 ? 2 * k : 2 * k - 1);
    }

    /// The part [first, last) of the interfaces of a row whose receiving cell on `side` is in [cell_lo, cell_hi).
    /// The receiving cell grows with the interface, so this is a range.
    template <std::size_t S>
    constexpr void
    flux_row_interfaces_in(const FluxRow<S>& row, std::size_t side, std::size_t cell_lo, std::size_t cell_hi, std::size_t& first, std::size_t& last)
    {
        const std::size_t cell = row.cell[side];
        first                  = cell_lo > cell ? std::min(row.len, flux_row_first_interface(row.mode[side], cell_lo - cell)) : 0;
        last                   = cell_hi > cell ? std::min(row.len, flux_row_first_interface(row.mode[side], cell_hi - cell)) : 0;
        last                   = std::max(first, last);
    }

    /// The cells [band * width, (band + 1) * width) are the band `band`; the last band takes all the cells that follow.
    struct FluxBands
    {
        std::size_t width;
        std::size_t count;

        std::size_t lo(std::size_t band) const
        {
            return band * width;
        }

        std::size_t hi(std::size_t band) const
        {
            return band + 1 == count ? std::numeric_limits<std::size_t>::max() : (band + 1) * width;
        }

        std::size_t band_of(std::size_t cell) const
        {
            return std::min(cell / width, count - 1);
        }
    };

    /// Calls emit(band, first, last) for the bands in which the row has interfaces that touch a cell,
    /// in increasing order of band: [first, last) holds the interfaces that touch a cell of the band
    /// on side 0 or on side 1 (or both: some of the interfaces in between touch the other band).
    template <std::size_t S, class Emit>
    void for_each_row_band(const FluxRow<S>& row, const FluxBands& bands, Emit&& emit)
    {
        std::array<std::size_t, 2> next{};
        std::array<std::size_t, 2> end{};
        for (std::size_t side = 0; side < 2; ++side)
        {
            if (row.cell[side] == no_flux_cell || row.len == 0)
            {
                next[side] = 1;
                end[side]  = 0; // nothing to visit
            }
            else
            {
                next[side] = bands.band_of(row.cell[side]);
                end[side]  = bands.band_of(row.cell[side] + flux_row_step(row.mode[side], row.len - 1)) + 1;
            }
        }
        while (next[0] < end[0] || next[1] < end[1])
        {
            constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
            const std::size_t band     = std::min(next[0] < end[0] ? next[0] : none, next[1] < end[1] ? next[1] : none);
            std::size_t first          = row.len;
            std::size_t last           = 0;
            for (std::size_t side = 0; side < 2; ++side)
            {
                if (next[side] < end[side] && next[side] == band)
                {
                    std::size_t f = 0;
                    std::size_t l = 0;
                    flux_row_interfaces_in(row, side, bands.lo(band), bands.hi(band), f, l);
                    if (f < l)
                    {
                        first = std::min(first, f);
                        last  = std::max(last, l);
                    }
                    ++next[side];
                }
            }
            if (first < last)
            {
                emit(band, first, last);
            }
        }
    }

    /// The lists of segments of the bands of a call, kept by the calling thread from one call to the next.
    struct FluxBandWorkspace
    {
        std::vector<std::size_t> position; // [chunk * bands + band]: the count, then the next place to write
        std::vector<std::size_t> start;    // the first segment of each band, and the end of the last
        std::unique_ptr<FluxSegment[]> segments;
        std::size_t capacity = 0;

        void reserve(std::size_t n)
        {
            if (n > capacity)
            {
                capacity = std::max(n, capacity + capacity / 2);
                segments = std::make_unique_for_overwrite<FluxSegment[]>(capacity);
            }
        }
    };

    inline FluxBandWorkspace& flux_band_workspace()
    {
        static thread_local FluxBandWorkspace workspace;
        return workspace;
    }

    /// Whether a loop over the rows of a table of a mesh with `n_cells` stored cells is run by several threads.
    inline bool flux_rows_in_parallel(std::size_t n_cells)
    {
        return available_threads() > 1 && n_cells >= thread_tuning().flux_parallel_min_cells;
    }

    /**
     * Calls apply(segment, cell_lo, cell_hi) for the segments of the rows of a table, in one parallel
     * region: `apply` adds the contributions of the interfaces of the segment that touch a cell of
     * [cell_lo, cell_hi), and no other, so that the calls of two threads write different cells. The
     * segments of a band come in the order of the table. Not to be called inside a parallel region.
     */
    template <std::size_t S, class Apply>
    void for_each_flux_segment_by_band(std::span<const FluxRow<S>> rows, std::size_t n_cells, Apply&& apply)
    {
        const std::size_t n_threads = static_cast<std::size_t>(available_threads());
        const std::size_t n_wanted  = n_threads * thread_tuning().flux_bands_per_thread; // bands
        FluxBands bands{};
        bands.width = (n_cells + n_wanted - 1) / n_wanted;
        bands.count = (n_cells + bands.width - 1) / bands.width;

        const std::size_t n_chunks = std::min(rows.size(), n_threads * 2);
        auto chunk_rows            = [&](std::size_t chunk)
        {
            return std::pair{rows.size() * chunk / n_chunks, rows.size() * (chunk + 1) / n_chunks};
        };

        auto& ws = flux_band_workspace();
        ws.position.assign(n_chunks * bands.count, 0);
        ws.start.assign(bands.count + 1, 0);
        const long chunks = static_cast<long>(n_chunks);
        const long n_band = static_cast<long>(bands.count);

#ifdef SAMURAI_WITH_OPENMP
#pragma omp parallel
#endif
        {
#ifdef SAMURAI_WITH_OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (long c = 0; c < chunks; ++c)
            {
                const auto [first_row, last_row] = chunk_rows(static_cast<std::size_t>(c));
                std::size_t* count               = ws.position.data() + static_cast<std::size_t>(c) * bands.count;
                for (std::size_t r = first_row; r < last_row; ++r)
                {
                    for_each_row_band(rows[r],
                                      bands,
                                      [&](std::size_t band, std::size_t, std::size_t)
                                      {
                                          ++count[band];
                                      });
                }
            }

            // The segments of a band are the ones of the chunk 0, then those of the chunk 1, ...: the order of the table.
#ifdef SAMURAI_WITH_OPENMP
#pragma omp single
#endif
            {
                std::size_t place = 0;
                for (std::size_t b = 0; b < bands.count; ++b)
                {
                    ws.start[b] = place;
                    for (std::size_t c = 0; c < n_chunks; ++c)
                    {
                        std::size_t& slot   = ws.position[c * bands.count + b];
                        const std::size_t n = slot;
                        slot                = place;
                        place += n;
                    }
                }
                ws.start[bands.count] = place;
                ws.reserve(place);
            }

#ifdef SAMURAI_WITH_OPENMP
#pragma omp for schedule(static, 1)
#endif
            for (long c = 0; c < chunks; ++c)
            {
                const auto [first_row, last_row] = chunk_rows(static_cast<std::size_t>(c));
                std::size_t* place               = ws.position.data() + static_cast<std::size_t>(c) * bands.count;
                for (std::size_t r = first_row; r < last_row; ++r)
                {
                    for_each_row_band(rows[r],
                                      bands,
                                      [&](std::size_t band, std::size_t first, std::size_t last)
                                      {
                                          ws.segments[place[band]++] = FluxSegment{r, first, last};
                                      });
                }
            }

#ifdef SAMURAI_WITH_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
            for (long b = 0; b < n_band; ++b)
            {
                const std::size_t band = static_cast<std::size_t>(b);
                for (std::size_t k = ws.start[band]; k < ws.start[band + 1]; ++k)
                {
                    apply(ws.segments[k], bands.lo(band), bands.hi(band));
                }
            }
        }
    }
}
