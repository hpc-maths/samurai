// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#ifdef SAMURAI_COUNT_FINER_LEVEL_PREDICTIONS
#include <atomic>
#endif
#include <cassert>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "../../../numeric/prediction.hpp"
#include "../../../reconstruction.hpp"
#include "../../../samurai_config.hpp"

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
     * The coarse cells [lo, lo + n_cols) that the rows of a 1D prediction read.
     */
    struct PredictionColumns1D
    {
        int lo             = 0;
        std::size_t n_cols = 0;
    };

    /**
     * Calls `f(i_row, coarse_cell, weight)` for each coarse cell read by the rows [first, first + n_rows) of the 1D prediction
     * of radius `prediction_stencil_radius`, delta_l levels finer.
     */
    template <std::size_t prediction_stencil_radius, class Func>
    void for_each_prediction_weight_1d(std::size_t delta_l, int first, std::size_t n_rows, Func&& f)
    {
        const int mask = (1 << delta_l) - 1;
        for (std::size_t i_row = 0; i_row < n_rows; ++i_row)
        {
            const int t = first + static_cast<int>(i_row);
            for (const auto& entry : prediction<prediction_stencil_radius>(delta_l, t & mask).coeff)
            {
                f(i_row, entry.first[0] + (t >> delta_l), entry.second);
            }
        }
    }

    /**
     * The columns of the rows [first, first + n_rows) of the 1D prediction of radius `prediction_stencil_radius`: the coarse
     * cells they read, without their weights.
     */
    template <std::size_t prediction_stencil_radius>
    PredictionColumns1D prediction_columns_1d(std::size_t delta_l, int first, std::size_t n_rows)
    {
        int lo = std::numeric_limits<int>::max();
        int hi = std::numeric_limits<int>::min();
        for_each_prediction_weight_1d<prediction_stencil_radius>(delta_l,
                                                                 first,
                                                                 n_rows,
                                                                 [&](std::size_t, int coarse_cell, double)
                                                                 {
                                                                     lo = std::min(lo, coarse_cell);
                                                                     hi = std::max(hi, coarse_cell);
                                                                 });
        return {lo, static_cast<std::size_t>(hi - lo + 1)};
    }

    /**
     * The rows [first, first + n_rows) of the 1D prediction of radius `prediction_stencil_radius`.
     * The columns are exactly the coarse cells these rows read. A prediction map in dim > 1 is
     * the tensor product of 1D maps, so it reads the cells of a box of such columns, the same
     * cells as portion() reads.
     */
    template <std::size_t prediction_stencil_radius>
    PredictionMatrix1D prediction_matrix_1d(std::size_t delta_l, int first, std::size_t n_rows)
    {
        const auto columns = prediction_columns_1d<prediction_stencil_radius>(delta_l, first, n_rows);

        PredictionMatrix1D m;
        m.lo     = columns.lo;
        m.n_rows = n_rows;
        m.n_cols = columns.n_cols;
        m.coeffs.assign(m.n_rows * m.n_cols, 0.);
        std::vector<bool> read(m.n_cols, false);
        for_each_prediction_weight_1d<prediction_stencil_radius>(delta_l,
                                                                 first,
                                                                 n_rows,
                                                                 [&](std::size_t i_row, int coarse_cell, double weight)
                                                                 {
                                                                     const auto i_col = static_cast<std::size_t>(coarse_cell - m.lo);
                                                                     m.coeffs[i_row * m.n_cols + i_col] = weight;
                                                                     read[i_col]                        = true;
                                                                 });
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
     * Whether the fluxes at finer levels copy the values of the coarse stencil instead of predicting them: the choice of the
     * scheme for a prediction stencil radius of 0 and at most 4 cells. Each fine flux of an interface is then the flux of
     * its coarse stencil, at the cell length of the finer level.
     */
    template <std::size_t stencil_size, std::size_t radius>
    inline constexpr bool finer_level_values_copied = radius == 0 && stencil_size <= 4;

    /**
     * Whether the fluxes at finer levels are implemented for a stencil of stencil_size cells: predicted values need an even
     * stencil, half of it on each side of the interface; copied values take any stencil.
     */
    template <std::size_t stencil_size, std::size_t radius>
    inline constexpr bool finer_level_flux_implemented = stencil_size % 2 == 0 || finer_level_values_copied<stencil_size, radius>;

    /**
     * The geometry of the prediction of the stencil values of the fine fluxes of an interface of direction d, delta_l > 0
     * levels finer (see FinerLevelPrediction): the box of coarse cells it reads, without the coefficients.
     */
    template <std::size_t dim, std::size_t stencil_size, std::size_t radius>
    class FinerLevelBox
    {
      public:

        static constexpr std::size_t prediction_stencil_radius = radius;

        FinerLevelBox() = default;

        FinerLevelBox(std::size_t d, std::size_t delta_l)
            : FinerLevelBox(d, delta_l, along_columns(delta_l), across_columns(delta_l))
        {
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

        // The stencil_size fine cells around the interface, along the direction d, from the coarse cell right of it
        static PredictionColumns1D along_columns(std::size_t delta_l)
        {
            return prediction_columns_1d<radius>(delta_l, -static_cast<int>(stencil_size / 2), stencil_size);
        }

        // The children of one coarse cell, across the direction d
        static PredictionColumns1D across_columns(std::size_t delta_l)
        {
            if constexpr (dim > 1)
            {
                return prediction_columns_1d<radius>(delta_l, 0, std::size_t{1} << delta_l);
            }
            else // 1D has no transverse direction
            {
                return {};
            }
        }

      protected:

        FinerLevelBox(std::size_t d, std::size_t delta_l, const PredictionColumns1D& along, const PredictionColumns1D& across)
            : m_d(d)
            , m_delta_l(delta_l)
        {
            static_assert(stencil_size % 2 == 0, "the fluxes at finer levels predict the values of a stencil of even size");
            assert(delta_l > 0);
            for (std::size_t k = 0; k < dim; ++k)
            {
                m_box_offset[k] = k == d ? along.lo : across.lo;
                m_box_shape[k]  = k == d ? along.n_cols : across.n_cols;
            }
        }

        std::size_t direction() const
        {
            return m_d;
        }

      private:

        std::size_t m_d       = 0;
        std::size_t m_delta_l = 0;
        std::array<int, dim> m_box_offset{};
        std::array<std::size_t, dim> m_box_shape{};
    };

#ifdef SAMURAI_COUNT_FINER_LEVEL_PREDICTIONS
    /**
     * The number of FinerLevelPrediction built by the program, defined only when SAMURAI_COUNT_FINER_LEVEL_PREDICTIONS is
     * defined, which the test targets do: the tests check with it that the coefficients of the prediction of a direction
     * are built once per evaluation of a scheme. The macro must be defined for every translation unit of a program, or none.
     */
    inline std::atomic<std::size_t>& finer_level_predictions_built()
    {
        static std::atomic<std::size_t> count{0};
        return count;
    }
#endif

    /**
     * The stencil values of the fine fluxes of an interface: [fine flux][stencil cell][component], as the flux tables pass
     * them to a flux kernel. The traversal of the interfaces has them in the same order, as the StencilValues its flux
     * function takes (see FinerLevelPrediction::predict_fine_stencils()).
     */
    template <class T, std::size_t stencil_size, std::size_t n_comp>
    class FineStencilValues
    {
      public:

        using cell_values_t    = std::array<T, n_comp>;
        using stencil_values_t = std::array<cell_values_t, stencil_size>;

        void resize(std::size_t n_fine_fluxes)
        {
            m_values.resize(n_fine_fluxes);
        }

        std::size_t size() const
        {
            return m_values.size();
        }

        stencil_values_t& operator[](std::size_t fine_flux)
        {
            return m_values[fine_flux];
        }

        const stencil_values_t& operator[](std::size_t fine_flux) const
        {
            return m_values[fine_flux];
        }

        // The values of each stencil cell of a fine flux, as a flux kernel reads them
        std::array<const T*, stencil_size> pointers(std::size_t fine_flux) const
        {
            std::array<const T*, stencil_size> values;
            for (std::size_t s = 0; s < stencil_size; ++s)
            {
                values[s] = m_values[fine_flux][s].data();
            }
            return values;
        }

      private:

        std::vector<stencil_values_t> m_values;
    };

    /**
     * The flux of an interface as the sum of its n_fine_fluxes fine fluxes: `flux_of(f, flux)` computes the fine flux f
     * and `add(sum, flux)` adds it to the sum, `fine_flux` holding each fine flux after the first. The fine fluxes are
     * computed in their order and added in this order, the first one being the start of the sum: the traversal of the
     * interfaces and the flux tables sum them here, so that they round alike.
     */
    template <class Flux, class FluxOf, class Add>
    SAMURAI_ALWAYS_INLINE void
    evaluate_and_sum_fine_fluxes(std::size_t n_fine_fluxes, Flux& sum, Flux& fine_flux, FluxOf&& flux_of, Add&& add)
    {
        flux_of(std::size_t{0}, sum);
        for (std::size_t f = 1; f < n_fine_fluxes; ++f)
        {
            flux_of(f, fine_flux);
            add(sum, fine_flux);
        }
    }

    /**
     * The stencil values of the fine fluxes of an interface of direction d, delta_l > 0 levels finer: stencil_size fine cells,
     * half on each side of the interface, for each of the 2^((dim-1) delta_l) children of the interface.
     *
     * The prediction is a tensor product of 1D predictions: it reads a box of coarse cells around the interface (see
     * FinerLevelBox), applies `along` in the direction d, then `across` in each other direction. The cells are numbered from
     * the cell right of the interface, the first child of which is the fine cell 0 of the matrices. WENO5 example with
     * delta_l = 1:
     *
     *                  x   x   x | x   x   x
     *            |___|___|___|___|___|___|___|___|
     *    |_______|_______|_______|_______|_______|_______|
     *                       left | right
     */
    template <std::size_t dim, std::size_t stencil_size, std::size_t radius>
    class FinerLevelPrediction : public FinerLevelBox<dim, stencil_size, radius>
    {
        using box_t = FinerLevelBox<dim, stencil_size, radius>;

      public:

        template <class T>
        using fine_values_t = std::array<T, stencil_size>; // the fine values of a stencil, along the direction d

        FinerLevelPrediction() = default;

        FinerLevelPrediction(std::size_t d, std::size_t delta_l)
            : FinerLevelPrediction(d,
                                   delta_l,
                                   prediction_matrix_1d<radius>(delta_l, -static_cast<int>(stencil_size / 2), stencil_size),
                                   dim > 1 ? prediction_matrix_1d<radius>(delta_l, 0, std::size_t{1} << delta_l) : PredictionMatrix1D{})
        {
        }

        using box_t::box_rows;
        using box_t::box_shape;
        using box_t::n_fine_fluxes;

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
                    const T u = box[offset + i * m_stride[this->direction()]];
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

        /**
         * The stencil values of the fine fluxes of an interface, each component predicted from its box. `rows` holds the
         * storage index of the first cell of each row of the box of the first interface of a row of interfaces, x fastest; the
         * interface `shift` reads box_shape()[0] consecutive cells from each, `shift` cells further. `read(index, c)` gives the
         * component c of the cell of storage index `index`, `write(f, s, c, value)` sets the component c of the stencil cell s
         * of the fine flux f: the only parts that depend on where the values are stored.
         */
        template <class T, std::size_t n_comp, class ReadValue, class WriteValue>
        void predict_fine_stencils(std::span<const std::size_t> rows, std::size_t shift, ReadValue&& read, WriteValue&& write) const
        {
            thread_local std::vector<T> box;

            assert(rows.size() == box_rows());
            const std::size_t n_x      = box_shape()[0];
            const std::size_t n_fluxes = n_fine_fluxes();
            box.resize(rows.size() * n_x);
            for (std::size_t c = 0; c < n_comp; ++c)
            {
                for (std::size_t i_row = 0; i_row < rows.size(); ++i_row)
                {
                    const std::size_t first = rows[i_row] + shift;
                    for (std::size_t i = 0; i < n_x; ++i)
                    {
                        box[i_row * n_x + i] = read(first + i, c);
                    }
                }
                const auto& predicted = predict(box);
                for (std::size_t f = 0; f < n_fluxes; ++f)
                {
                    for (std::size_t s = 0; s < stencil_size; ++s)
                    {
                        write(f, s, c, predicted[f][s]);
                    }
                }
            }
        }

        // The same into FineStencilValues
        template <class T, std::size_t n_comp, class ReadValue>
        void predict_fine_stencils(std::span<const std::size_t> rows,
                                   std::size_t shift,
                                   ReadValue&& read,
                                   FineStencilValues<T, stencil_size, n_comp>& fine_stencils) const
        {
            fine_stencils.resize(n_fine_fluxes());
            predict_fine_stencils<T, n_comp>(rows,
                                             shift,
                                             std::forward<ReadValue>(read),
                                             [&](std::size_t f, std::size_t s, std::size_t c, T value)
                                             {
                                                 fine_stencils[f][s][c] = value;
                                             });
        }

      private:

        FinerLevelPrediction(std::size_t d, std::size_t delta_l, PredictionMatrix1D along, PredictionMatrix1D across)
            : box_t(d, delta_l, {along.lo, along.n_cols}, {across.lo, across.n_cols})
            , m_along(std::move(along))
            , m_across(std::move(across))
        {
#ifdef SAMURAI_COUNT_FINER_LEVEL_PREDICTIONS
            finer_level_predictions_built().fetch_add(1, std::memory_order_relaxed);
#endif
            for (std::size_t k = 0, o = 0; k < dim; ++k)
            {
                m_stride[k] = k == 0 ? 1 : m_stride[k - 1] * box_shape()[k - 1];
                if (k != d)
                {
                    m_other_dirs[o++] = k;
                    m_n_coarse_across *= m_across.n_cols;
                }
            }
        }

        PredictionMatrix1D m_along;              // the stencil_size fine cells around the interface
        PredictionMatrix1D m_across;             // the children of one coarse cell
        std::array<std::size_t, dim> m_stride{}; // of the box, x fastest
        std::array<std::size_t, dim> m_other_dirs{};
        std::size_t m_n_coarse_across = 1; // coarse positions across the direction d
    };

    /**
     * The largest number of levels between the interfaces of `mesh` and the level their fluxes are computed at: the one of
     * the interfaces of its min level.
     */
    template <class Mesh>
    std::size_t finer_level_max_delta(const Mesh& mesh, int finer_level_flux)
    {
        return finer_level_delta(mesh.min_level(), finer_level_flux, mesh.max_level());
    }

    /**
     * One `Item(d, delta_l)` per delta_l from 1 to max_delta_l, indexed by delta_l (the first one, of delta_l = 0, is not
     * used): the boxes (FinerLevelBox) or the predictions (FinerLevelPrediction) of the direction d.
     */
    template <class Item>
    std::vector<Item> finer_level_items(std::size_t d, std::size_t max_delta_l)
    {
        std::vector<Item> items(max_delta_l + 1);
        for (std::size_t delta_l = 1; delta_l <= max_delta_l; ++delta_l)
        {
            items[delta_l] = Item(d, delta_l);
        }
        return items;
    }
}
