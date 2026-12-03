// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The loop over the rows of a flux table run by bands of cells (flux_bands.hpp): it gives the bits of the
// sequential loop, for any number of threads, on tables in which many rows add to the same cells.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#ifdef SAMURAI_WITH_OPENMP
#include <omp.h>
#endif

#include <samurai/arguments.hpp>
#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

namespace samurai
{
    namespace
    {
        using detail::FluxRow;
        using detail::no_flux_cell;

        constexpr std::size_t S      = 2;
        constexpr std::size_t n_comp = 2;

        // A non-linear flux whose round-off depends on the order of the sums that receive it.
        struct MixingKernel
        {
            void operator()(std::size_t d, const std::array<const double*, S>& u, double h, double* flux) const
            {
                flux[0] = (0.1 * static_cast<double>(d + 1)) * u[0][0] * u[1][1] + h * u[1][0] / (1.0 + u[0][1] * u[0][1]);
                flux[1] = u[0][1] / (1.0 + u[1][0] * u[1][0]) - 0.3 * u[1][1] * h;
            }
        };

        // Rows that overlap: the cells that receive are drawn at random, so that several rows, of the
        // same side or of different sides, add to the same cell.
        std::vector<FluxRow<S>> random_rows(std::size_t n_cells, std::size_t n_rows, unsigned seed)
        {
            std::mt19937 gen(seed);
            std::vector<FluxRow<S>> rows;
            for (std::size_t r = 0; r < n_rows; ++r)
            {
                FluxRow<S> row{};
                row.len                = 1 + gen() % 300;
                const auto m0          = static_cast<std::uint8_t>(gen() % 3);
                const auto m1          = static_cast<std::uint8_t>(gen() % 3);
                row.mode               = {m0, m1};
                const std::size_t span = row.len + 1; // beyond the largest step of a receiving cell
                row.stencil[0]         = gen() % (n_cells - row.len - 1);
                row.stencil[1]         = row.stencil[0] + 1;
                for (std::size_t side = 0; side < 2; ++side)
                {
                    row.cell[side] = gen() % 7 == 0 ? no_flux_cell : gen() % (n_cells - span);
                }
                row.factor = {0.5 + 0.001 * static_cast<double>(gen() % 100), 1.0 / (1.0 + static_cast<double>(gen() % 17))};
                row.h      = 0.25;
                rows.push_back(row);
            }
            return rows;
        }

        std::vector<double>
        run_table(const std::vector<FluxRow<S>>& rows, const std::vector<double>& input, std::size_t n_cells, bool by_band)
        {
            std::vector<double> output(n_cells * n_comp, 1.0);
            const std::span<const FluxRow<S>> table(rows);
            if (by_band)
            {
                detail::apply_flux_rows_by_band<S, n_comp, n_comp>(MixingKernel{}, table, 1, input.data(), n_cells, output.data());
            }
            else
            {
                detail::apply_flux_rows<S, n_comp, n_comp>(MixingKernel{}, table, 1, input.data(), output.data());
            }
            return output;
        }

        bool same_bits(const std::vector<double>& a, const std::vector<double>& b)
        {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
        }
    }

    TEST(flux_bands, interfaces_in_a_band_are_a_range)
    {
        // the first interface of a row whose receiving cell reaches k, for the three ways a cell moves
        for (std::size_t k = 0; k < 20; ++k)
        {
            for (std::uint8_t mode = 0; mode < 3; ++mode)
            {
                const std::size_t first = detail::flux_row_first_interface(mode, k);
                EXPECT_GE(detail::flux_row_step(mode, first), k);
                if (first > 0)
                {
                    EXPECT_LT(detail::flux_row_step(mode, first - 1), k);
                }
            }
        }
    }

    TEST(flux_bands, the_bands_of_a_row_cover_its_interfaces)
    {
        const auto rows = random_rows(5000, 400, 1);
        for (std::size_t width : {std::size_t{1}, std::size_t{7}, std::size_t{64}, std::size_t{1000}, std::size_t{6000}})
        {
            detail::FluxBands bands{width, (5000 + width - 1) / width};
            for (const auto& row : rows)
            {
                // every interface that touches a cell is in the segment of the band of that cell
                std::vector<std::array<bool, 2>> seen(row.len, {false, false});
                std::size_t previous = 0;
                bool first_band      = true;
                detail::for_each_row_band(row,
                                          bands,
                                          [&](std::size_t band, std::size_t first, std::size_t last)
                                          {
                                              EXPECT_TRUE(first_band || band > previous);
                                              first_band = false;
                                              previous   = band;
                                              EXPECT_LT(first, last);
                                              EXPECT_LE(last, row.len);
                                              for (std::size_t ii = first; ii < last; ++ii)
                                              {
                                                  for (std::size_t side = 0; side < 2; ++side)
                                                  {
                                                      if (row.cell[side] != no_flux_cell)
                                                      {
                                                          const std::size_t cell = row.cell[side] + detail::flux_row_step(row.mode[side], ii);
                                                          if (bands.band_of(cell) == band)
                                                          {
                                                              seen[ii][side] = true;
                                                          }
                                                      }
                                                  }
                                              }
                                          });
                for (std::size_t ii = 0; ii < row.len; ++ii)
                {
                    for (std::size_t side = 0; side < 2; ++side)
                    {
                        EXPECT_EQ(seen[ii][side], row.cell[side] != no_flux_cell);
                    }
                }
            }
        }
    }

    TEST(flux_bands, by_band_is_the_sequential_loop_to_the_bit)
    {
        constexpr std::size_t n_cells = 30000;
        std::mt19937 gen(7);
        std::uniform_real_distribution<double> dist(0.1, 2.0);
        std::vector<double> input(n_cells * n_comp);
        for (auto& v : input)
        {
            v = dist(gen);
        }
        // far more rows than bands, so that the cells receive many contributions
        for (unsigned seed : {1U, 2U, 3U})
        {
            const auto rows     = random_rows(n_cells, 3000, seed);
            const auto expected = run_table(rows, input, n_cells, false);
#ifdef SAMURAI_WITH_OPENMP
            const int previous = omp_get_max_threads();
            for (int threads : {1, 2, 3, 8})
            {
                omp_set_num_threads(threads);
                EXPECT_TRUE(same_bits(run_table(rows, input, n_cells, true), expected)) << threads << " threads, seed " << seed;
            }
            omp_set_num_threads(previous);
#else
            EXPECT_TRUE(same_bits(run_table(rows, input, n_cells, true), expected)) << "seed " << seed;
#endif
        }
    }

    TEST(flux_bands, empty_and_tiny_tables)
    {
        std::vector<double> input(100 * n_comp, 1.0);
        EXPECT_TRUE(same_bits(run_table({}, input, 100, true), run_table({}, input, 100, false)));
        const auto rows = random_rows(100, 3, 5);
        EXPECT_TRUE(same_bits(run_table(rows, input, 100, true), run_table(rows, input, 100, false)));
    }
}
