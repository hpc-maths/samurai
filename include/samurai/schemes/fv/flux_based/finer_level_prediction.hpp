// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <limits>
#include <vector>

#include "../../../numeric/prediction.hpp"

// The prediction of the stencil values of the fluxes at finer levels (--finer-level-flux): the flux through an
// interface of level l is the sum of the fluxes through its children at level l + delta_l, each computed on
// stencil values predicted from the cells of level l. Shared by the traversal of the interfaces
// (flux_based_scheme__nonlin.hpp) and by the flux tables (flux_kernel.hpp).
namespace samurai::detail
{
    /**
     * A 1D prediction as a dense matrix: row i predicts the fine cell `first + i`, delta_l levels
     * finer, from the coarse cells [lo, lo + n_cols). Fine and coarse cells are numbered from the
     * same coarse cell 0, so the fine cell t lies in the coarse cell t >> delta_l.
     */
    struct PredictionMatrix1D
    {
        int lo             = 0;
        std::size_t n_rows = 0;
        std::size_t n_cols = 0;
        std::vector<double> coeffs; // row-major

        double operator()(std::size_t i_row, std::size_t i_col) const
        {
            return coeffs[i_row * n_cols + i_col];
        }
    };

    /**
     * The rows [first, first + n_rows) of the 1D prediction of radius `prediction_stencil_radius`.
     * The columns are exactly the coarse cells these rows read. A prediction map in dim > 1 is
     * the tensor product of 1D maps, so it reads the cells of a box of such columns, the same
     * cells as portion() reads.
     */
    template <std::size_t prediction_stencil_radius>
    PredictionMatrix1D prediction_matrix_1d(std::size_t delta_l, int first, std::size_t n_rows)
    {
        const int mask = (1 << delta_l) - 1;

        // The coarse cells read by the fine cell t, with their weights.
        auto map_of = [&](std::size_t i_row) -> const auto&
        {
            const int t = first + static_cast<int>(i_row);
            return prediction<prediction_stencil_radius>(delta_l, t & mask).coeff;
        };
        auto coarse_cell = [&](std::size_t i_row, const auto& entry)
        {
            const int t = first + static_cast<int>(i_row);
            return entry.first[0] + (t >> delta_l);
        };

        int lo = std::numeric_limits<int>::max();
        int hi = std::numeric_limits<int>::min();
        for (std::size_t i_row = 0; i_row < n_rows; ++i_row)
        {
            for (const auto& entry : map_of(i_row))
            {
                lo = std::min(lo, coarse_cell(i_row, entry));
                hi = std::max(hi, coarse_cell(i_row, entry));
            }
        }

        PredictionMatrix1D m;
        m.lo     = lo;
        m.n_rows = n_rows;
        m.n_cols = static_cast<std::size_t>(hi - lo + 1);
        m.coeffs.assign(m.n_rows * m.n_cols, 0.);
        std::vector<bool> read(m.n_cols, false);
        for (std::size_t i_row = 0; i_row < n_rows; ++i_row)
        {
            for (const auto& entry : map_of(i_row))
            {
                const auto i_col                   = static_cast<std::size_t>(coarse_cell(i_row, entry) - lo);
                m.coeffs[i_row * m.n_cols + i_col] = entry.second;
                read[i_col]                        = true;
            }
        }
        // No gap: every column is read by some row.
        assert(std::find(read.begin(), read.end(), false) == read.end());
        return m;
    }

    /**
     * The number of levels between the interfaces of `level` and the level their fluxes are computed at:
     * `finer_level_flux` levels finer, or max_level if it is negative, never beyond max_level.
     */
    inline std::size_t finer_level_delta(std::size_t level, int finer_level_flux, std::size_t max_level)
    {
        return (finer_level_flux < 0) ? max_level - level : std::min(level + static_cast<std::size_t>(finer_level_flux), max_level) - level;
    }

    /**
     * The stencil values of the fine fluxes of an interface of direction d, delta_l > 0 levels finer: stencil_size fine cells,
     * half on each side of the interface, for each of the 2^((dim-1) delta_l) children of the interface.
     *
     * The prediction is a tensor product of 1D predictions: it reads a box of coarse cells around the interface, applies
     * `along` in the direction d, then `across` in each other direction. The cells are numbered from the cell right of the
     * interface, the first child of which is the fine cell 0 of the matrices. WENO5 example with delta_l = 1:
     *
     *                  x   x   x | x   x   x
     *            |___|___|___|___|___|___|___|___|
     *    |_______|_______|_______|_______|_______|_______|
     *                       left | right
     */
    template <std::size_t dim, std::size_t stencil_size, std::size_t radius>
    class FinerLevelPrediction
    {
      public:

        template <class T>
        using fine_values_t = std::array<T, stencil_size>; // the fine values of a stencil, along the direction d

        FinerLevelPrediction() = default;

        FinerLevelPrediction(std::size_t d, std::size_t delta_l)
            : m_d(d)
            , m_delta_l(delta_l)
        {
            assert(delta_l > 0);
            static_assert(stencil_size % 2 == 0, "the fluxes at finer levels need a stencil of even size");
            m_along = prediction_matrix_1d<radius>(delta_l, -static_cast<int>(stencil_size / 2), stencil_size);
            if constexpr (dim > 1) // 1D has no transverse direction
            {
                m_across = prediction_matrix_1d<radius>(delta_l, 0, std::size_t{1} << delta_l);
            }
            for (std::size_t k = 0, o = 0; k < dim; ++k)
            {
                m_box_offset[k] = k == d ? m_along.lo : m_across.lo;
                m_box_shape[k]  = k == d ? m_along.n_cols : m_across.n_cols;
                m_stride[k]     = k == 0 ? 1 : m_stride[k - 1] * m_box_shape[k - 1];
                if (k != d)
                {
                    m_other_dirs[o++] = k;
                    m_n_coarse_across *= m_across.n_cols;
                }
            }
        }

        std::size_t delta_l() const
        {
            return m_delta_l;
        }

        // The number of fine fluxes of an interface.
        std::size_t n_fine_fluxes() const
        {
            return std::size_t{1} << ((dim - 1) * m_delta_l);
        }

        // The first cell of the box, as an offset from the cell right of the interface.
        const std::array<int, dim>& box_offset() const
        {
            return m_box_offset;
        }

        // The number of cells of the box in each direction.
        const std::array<std::size_t, dim>& box_shape() const
        {
            return m_box_shape;
        }

        // The number of rows of the box, its lines of cells along x.
        std::size_t box_rows() const
        {
            std::size_t n_rows = 1;
            for (std::size_t k = 1; k < dim; ++k)
            {
                n_rows *= m_box_shape[k];
            }
            return n_rows;
        }

        /**
         * From the values of one component on the box, x fastest, the fine values of the stencil of each fine flux: the fine
         * flux c1 + n_children * c2 uses the children c1 and c2 in the other directions, lowest first. The result is valid until
         * the next call on the same thread.
         */
        template <class T>
        const std::vector<fine_values_t<T>>& predict(const std::vector<T>& box) const
        {
            struct Buffers
            {
                std::vector<fine_values_t<T>> in;
                std::vector<fine_values_t<T>> out;
            };

            thread_local Buffers buf;

            const auto& along  = m_along;
            const auto& across = m_across;

            // Along the flux direction: one fine_values_t per coarse position across, lowest direction fastest.
            buf.in.resize(m_n_coarse_across);
            for (std::size_t j = 0; j < m_n_coarse_across; ++j)
            {
                std::size_t offset = 0;
                for (std::size_t o = 0, rest = j; o + 1 < dim; ++o)
                {
                    offset += (rest % across.n_cols) * m_stride[m_other_dirs[o]];
                    rest /= across.n_cols;
                }
                fine_values_t<T> values{};
                for (std::size_t i = 0; i < along.n_cols; ++i)
                {
                    const T u = box[offset + i * m_stride[m_d]];
                    for (std::size_t s = 0; s < stencil_size; ++s)
                    {
                        values[s] += along(s, i) * u;
                    }
                }
                buf.in[j] = values;
            }

            // Across: one direction at a time. buf.in is [outer][coarse][inner]: the inner
            // directions are already children, the outer ones still coarse.
            std::size_t inner = 1;
            std::size_t outer = m_n_coarse_across;
            for (std::size_t o = 0; o + 1 < dim; ++o)
            {
                outer /= across.n_cols;
                buf.out.resize(outer * across.n_rows * inner);
                for (std::size_t p = 0; p < outer; ++p)
                {
                    for (std::size_t c = 0; c < across.n_rows; ++c)
                    {
                        for (std::size_t q = 0; q < inner; ++q)
                        {
                            fine_values_t<T> values{};
                            for (std::size_t j = 0; j < across.n_cols; ++j)
                            {
                                const double coeff = across(c, j);
                                const auto& src    = buf.in[(p * across.n_cols + j) * inner + q];
                                for (std::size_t s = 0; s < stencil_size; ++s)
                                {
                                    values[s] += coeff * src[s];
                                }
                            }
                            buf.out[(p * across.n_rows + c) * inner + q] = values;
                        }
                    }
                }
                std::swap(buf.in, buf.out);
                inner *= across.n_rows;
            }
            return buf.in;
        }

      private:

        std::size_t m_d       = 0;
        std::size_t m_delta_l = 0;
        PredictionMatrix1D m_along;  // the stencil_size fine cells around the interface
        PredictionMatrix1D m_across; // the children of one coarse cell
        std::array<int, dim> m_box_offset{};
        std::array<std::size_t, dim> m_box_shape{};
        std::array<std::size_t, dim> m_stride{}; // of the box, x fastest
        std::array<std::size_t, dim> m_other_dirs{};
        std::size_t m_n_coarse_across = 1; // coarse positions across the direction d
    };
}
