// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../field/concepts.hpp"
#include "../operators_base.hpp"
#include "../static_algorithm.hpp"
#include "../utils.hpp"
#include "prediction_coefficients.hpp"

namespace samurai
{
    namespace detail
    {
        /**
         * Sums the prediction stencil of one coarse row over the directions above x.
         *
         * A fine cell is predicted from the coarse cells around its parent, up to the stencil
         * radius r away in each direction. Each parent has two children per direction, of parity
         * 0 (low child) or 1 (high child). The weight of a coarse cell is a product of one 1D
         * weight per direction, so the sum is done one direction at a time: y (then z) here, and
         * x last in predict_rows(). In 2D with radius 1, around the coarse row y:
         * @code
         *   coarse row y+1 --+
         *   coarse row y   --+--> weights[0]: fine row 2y      (low children)
         *   coarse row y-1 --+--> weights[1]: fine row 2y + 1  (high children, n_fine_rows_per_direction = 2 only)
         * @endcode
         * - @c n_fine_rows_per_direction = 1: one fine row, of either parity (prediction ghosts).
         * - @c n_fine_rows_per_direction = 2: all the child rows of the coarse row at once, which share the work.
         *
         * Preconditions:
         * - @a stencil_rows gives every coarse row of the stencil;
         * - the fields store the @a n_comp components of a cell next to each other.
         */
        template <std::size_t n_fine_rows_per_direction, std::size_t radius, std::size_t n_comp, std::size_t dim_, class StencilRows>
        struct stencil_contraction
        {
            static constexpr std::size_t dim = dim_;
            /// Number of 1D weights, 2r+1.
            static constexpr std::size_t stencil_size = PredictionCoefficients<radius>::size;
            /// Number of fine rows predicted together.
            static constexpr std::size_t n_rows = ce_pow(n_fine_rows_per_direction, dim - 1);
            /// Number of parents per pass along x, chosen so that the buffers stay under about
            /// 128 KiB.
            static constexpr std::size_t chunk = std::clamp<std::size_t>(8192 / (n_rows * n_comp), stencil_size + 3, stencil_size + 63)
                                               - 2 * radius;
            /// Distance, in doubles, between two rows of a buffer.
            static constexpr std::size_t stride = (chunk + 2 * radius) * n_comp;

            using value_t = typename StencilRows::value_t;
            using range_t = typename StencilRows::range_t;
            /// Coordinates above x: element d is direction d+1.
            using row_t = std::array<value_t, dim - 1>;

            /// Where the coarse rows of the stencil are read (see lca_stencil_rows and listed_stencil_rows).
            const StencilRows& stencil_rows;
            /// The 1D weights of the low child (weights[0]) and of the high child (weights[1]).
            const std::array<std::array<double, stencil_size>, 2>& weights;
            /// The coarse row: parent of the first fine row.
            row_t parent;
            /// Parity of the first fine row in each direction above x.
            row_t parity;
            /// First coarse column of the current pass: its first parent minus r.
            value_t x_lo = 0;
            /// One past the last coarse column of the current pass: its last parent plus r + 1.
            value_t x_hi = 0;

            /**
             * Sums directions 1 to N of the stencil over the columns [x_lo, x_hi) and returns
             * the resulting rows. @a range is where stencil_rows looks for the rows of direction N.
             * Each row of direction N is found by stencil_rows.down(N, range, y, k), which takes
             * what its source needs and ignores the rest: lca_stencil_rows finds the row of
             * coordinate y in direction N, listed_stencil_rows takes the k-th row of the list.
             * The n_fine_rows_per_direction^N rows go to @a out, @ref stride doubles apart; the parity in
             * direction N changes slowest. N == 0 sums nothing: it returns a pointer into the
             * source row, which must hold the columns [x_lo, x_hi) next to each other.
             */
            template <std::size_t N>
            SAMURAI_INLINE const auto* contract(const range_t& range, double* out) const
            {
                if constexpr (N == 0)
                {
                    return stencil_rows.row(range, x_lo, x_hi, n_comp);
                }
                else
                {
                    constexpr std::size_t n_sub = ce_pow(n_fine_rows_per_direction, N - 1);
                    const std::size_t len       = static_cast<std::size_t>(x_hi - x_lo) * n_comp;
                    std::array<double, N == 1 ? 0 : n_sub * stride> sub;

                    for (std::size_t k = 0; k < stencil_size; ++k)
                    {
                        const value_t y  = parent[N - 1] + static_cast<value_t>(k) - static_cast<value_t>(radius);
                        const auto* rows = contract<N - 1>(stencil_rows.down(N, range, y, k), sub.data());

                        for (std::size_t q = 0; q < n_fine_rows_per_direction; ++q)
                        {
                            const double weight = weights[static_cast<std::size_t>(parity[N - 1]) + q][k];
                            for (std::size_t s = 0; s < n_sub; ++s)
                            {
                                double* o     = out + (q * n_sub + s) * stride;
                                const auto* r = rows + s * stride;
                                for (std::size_t m = 0; m < len; ++m)
                                {
                                    o[m] = (k == 0 ? 0. : o[m]) + weight * r[m];
                                }
                            }
                        }
                    }
                    return static_cast<const double*>(out);
                }
            }
        };

        /// The coarse rows of a prediction stencil, found in a level cell array: every coarse
        /// cell of the stencil must exist in @a lca.
        template <class LCA, class Value>
        struct lca_stencil_rows
        {
            using value_t = typename LCA::interval_t::value_t;

            /// A range of intervals of lca[d].
            struct range_t
            {
                std::size_t start;
                std::size_t end;
            };

            const LCA& lca;
            const Value* src;

            /// Where to look for the rows of the last direction.
            range_t all() const
            {
                return {0, lca[LCA::dim - 1].size()};
            }

            /// Where to look for the rows of direction N - 1, in the row @a y of direction N.
            SAMURAI_INLINE range_t down(std::size_t N, const range_t& range, value_t y, std::size_t) const
            {
                const auto off = static_cast<std::size_t>(find(N, range, y).index + y);
                return {lca.offsets(N)[off], lca.offsets(N)[off + 1]};
            }

            /// The values of the row from the column @a x_lo: one interval over [x_lo, x_hi).
            SAMURAI_INLINE const Value* row(const range_t& range, value_t x_lo, [[maybe_unused]] value_t x_hi, std::size_t n_comp) const
            {
                const auto& x_interval = find(0, range, x_lo);
                assert(x_interval.contains(x_hi - 1) && "prediction: a row of the stencil is not contiguous");
                return src + static_cast<std::size_t>(x_interval.index + x_lo) * n_comp;
            }

            /// The interval of lca[d] in @a range that contains @a v; it must exist.
            SAMURAI_INLINE const auto& find(std::size_t d, const range_t& range, value_t v) const
            {
                const auto first = lca[d].cbegin();
                const auto pos   = interval_search(first + static_cast<std::ptrdiff_t>(range.start),
                                                 first + static_cast<std::ptrdiff_t>(range.end),
                                                 v);
                assert(pos >= 0 && "prediction: a cell of the stencil is missing");
                return lca[d][range.start + static_cast<std::size_t>(pos)];
            }
        };

        /// The coarse rows of a prediction stencil, listed beforehand: the storage index of the
        /// column @a x0 of each row, the last direction changing slowest.
        template <std::size_t stencil_size, class Value>
        struct listed_stencil_rows
        {
            using value_t = std::ptrdiff_t;

            /// Position of a row, or of the first of a group of rows, in the list.
            struct range_t
            {
                std::size_t first;
            };

            // stencil_size^(dim - 1) rows; a pointer, not a span: with a span, the ghost update of
            // advection 3D takes 7 % longer (GCC 15)
            const std::size_t* list;
            const Value* src;
            value_t x0;

            range_t all() const
            {
                return {0};
            }

            /// The k-th row of the stencil in direction N, whatever its coordinate.
            SAMURAI_INLINE range_t down(std::size_t, const range_t& range, value_t, std::size_t k) const
            {
                return {range.first * stencil_size + k};
            }

            SAMURAI_INLINE const Value* row(const range_t& range, value_t x_lo, value_t, std::size_t n_comp) const
            {
                return src + (list[range.first] + static_cast<std::size_t>(x_lo - x0)) * n_comp;
            }
        };

        /**
         * Predicts the fine cells [f_lo, f_hi) of n_fine_rows_per_direction^(dim-1) fine rows from the coarse rows
         * @a stencil_rows gives. Works in passes of at most @c chunk parents along x: contract()
         * sums the directions above x, then each fine cell sums the 2r+1 columns around its
         * parent with the x weights of its parity.
         *
         * @param dest         values written
         * @param dest_rows    storage index of the cell f_lo of each fine row, in the order contract() writes them
         * @param stencil_rows the coarse rows read
         * @param f_lo         first fine column
         * @param f_hi         one past the last fine column
         * @param parent       the coarse row, parent of the first fine row
         * @param parity       parity of the first fine row in each direction above x
         */
        template <std::size_t n_fine_rows_per_direction, std::size_t radius, std::size_t n_comp, std::size_t dim, class Dest, class StencilRows>
        SAMURAI_INLINE void predict_rows_from(Dest* dest,
                                              const std::array<std::size_t, ce_pow(n_fine_rows_per_direction, dim - 1)>& dest_rows,
                                              const StencilRows& stencil_rows,
                                              typename StencilRows::value_t f_lo,
                                              typename StencilRows::value_t f_hi,
                                              const std::array<typename StencilRows::value_t, dim - 1>& parent,
                                              const std::array<typename StencilRows::value_t, dim - 1>& parity)
        {
            using contraction_t   = stencil_contraction<n_fine_rows_per_direction, radius, n_comp, dim, StencilRows>;
            using value_t         = typename contraction_t::value_t;
            constexpr auto stride = contraction_t::stride;
            constexpr auto chunk  = static_cast<value_t>(contraction_t::chunk);

            const std::array<std::array<double, contraction_t::stencil_size>, 2> weights = {
                {prediction_coefficients<radius>(0, 0).c, prediction_coefficients<radius>(1, 0).c}
            };

            contraction_t contraction{stencil_rows, weights, parent, parity};

            // Output of contract(); unused in 1D, where contract() points into the source.
            std::array<double, contraction_t::n_rows * stride> rows;
            const value_t c_lo = f_lo >> 1;
            const value_t c_hi = ((f_hi - 1) >> 1) + 1;
            for (value_t parent_lo = c_lo; parent_lo < c_hi; parent_lo += chunk)
            {
                const value_t parent_hi     = std::min(c_hi, parent_lo + chunk);
                contraction.x_lo            = parent_lo - static_cast<value_t>(radius);
                contraction.x_hi            = parent_hi + static_cast<value_t>(radius);
                const auto* contracted_rows = contraction.template contract<dim - 1>(stencil_rows.all(), rows.data());

                // x last: fine cell f uses the 2r+1 columns centred on its parent.
                for (std::size_t q = 0; q < dest_rows.size(); ++q)
                {
                    for (value_t f = std::max(f_lo, 2 * parent_lo); f < std::min(f_hi, 2 * parent_hi); ++f)
                    {
                        const auto& x_weights  = weights[static_cast<std::size_t>(f & 1)];
                        const auto* src_values = contracted_rows + q * stride + static_cast<std::size_t>((f >> 1) - parent_lo) * n_comp;
                        auto* dest_values      = dest + (dest_rows[q] + static_cast<std::size_t>(f - f_lo)) * n_comp;
                        for (std::size_t n = 0; n < n_comp; ++n)
                        {
                            double v = 0.;
                            for (std::size_t s = 0; s < contraction_t::stencil_size; ++s)
                            {
                                v += x_weights[s] * src_values[s * n_comp + n];
                            }
                            dest_values[n] = v;
                        }
                    }
                }
            }
        }

        /**
         * Predicts the fine cells [f_lo, f_hi) of the fine row @a first (n_fine_rows_per_direction = 1), or of all
         * the child rows of its coarse row (n_fine_rows_per_direction = 2), from their parents at fine_level - 1,
         * found in the reference mesh.
         *
         * @param dest       field written at @a fine_level (can be @a src)
         * @param src        field read at @a fine_level - 1
         * @param fine_level level of the predicted cells
         * @param f_lo       first fine column
         * @param f_hi       one past the last fine column
         * @param first      first fine row, as coordinates above x; even when n_fine_rows_per_direction = 2
         */
        template <std::size_t n_fine_rows_per_direction, std::size_t radius, class DEST, class SRC, class Row>
        SAMURAI_INLINE void predict_rows(DEST& dest,
                                         const SRC& src,
                                         std::size_t fine_level,
                                         typename SRC::mesh_t::interval_t::value_t f_lo,
                                         typename SRC::mesh_t::interval_t::value_t f_hi,
                                         const Row& first)
        {
            using mesh_id_t       = typename SRC::mesh_t::mesh_id_t;
            constexpr auto n_comp = SRC::n_comp;
            const auto& lca       = src.mesh()[mesh_id_t::reference][fine_level - 1];
            constexpr auto dim    = std::decay_t<decltype(lca)>::dim;
            using stencil_rows_t  = lca_stencil_rows<std::decay_t<decltype(lca)>, std::decay_t<decltype(*src.data())>>;
            using value_t         = typename stencil_rows_t::value_t;

            std::array<value_t, dim - 1> parent;
            std::array<value_t, dim - 1> parity;
            for (std::size_t d = 0; d < dim - 1; ++d)
            {
                parent[d] = first[d] >> 1;
                parity[d] = first[d] & 1;
            }

            // Storage index of cell f_lo in each fine row, in the order contract() writes them.
            std::array<std::size_t, ce_pow(n_fine_rows_per_direction, dim - 1)> dest_rows;
            for (std::size_t q = 0; q < dest_rows.size(); ++q)
            {
                std::array<value_t, dim - 1> fine_row;
                for (std::size_t d = 0, digits = q; d < dim - 1; ++d, digits /= n_fine_rows_per_direction)
                {
                    fine_row[d] = first[d] + static_cast<value_t>(digits % n_fine_rows_per_direction);
                }
                dest_rows[q] = memory_offset(dest.mesh(), {fine_level, f_lo, fine_row});
            }

            predict_rows_from<n_fine_rows_per_direction, radius, n_comp, dim>(dest.data(),
                                                                              dest_rows,
                                                                              stencil_rows_t{lca, src.data()},
                                                                              f_lo,
                                                                              f_hi,
                                                                              parent,
                                                                              parity);
        }
    }

    /////////////////////////
    // prediction operator //
    /////////////////////////

    template <std::size_t dim, class TInterval>
    class prediction_op : public field_operator_base<dim, TInterval>
    {
      public:

        INIT_OPERATOR(prediction_op)

        /**
         * With @a dest_on_level, predicts the 2^dim children of every cell of @c i at
         * @c level + 1. Otherwise predicts the cells of @c i at @c level from their parents
         * (prediction ghosts).
         */
        template <class DEST, class SRC, std::size_t radius, bool dest_on_level>
        SAMURAI_INLINE void operator()(Dim<dim>,
                                       DEST& dest,
                                       const SRC& src,
                                       std::integral_constant<std::size_t, radius>,
                                       std::integral_constant<bool, dest_on_level>) const
        {
            static_assert(DEST::n_comp == SRC::n_comp, "Source and destination fields must have the same number of components");
            using value_t = typename TInterval::value_t;

            constexpr std::size_t n_fine_rows_per_direction = dest_on_level ? 2 : 1; // fine rows per row of i, in each direction above x
            // 2 for the children of i, at level + 1, and 1 for prediction ghosts, at level:
            // the fine columns and rows are those of i times scale
            const auto scale = static_cast<value_t>(n_fine_rows_per_direction);

            std::array<value_t, dim - 1> first; // the first fine row
            for (std::size_t d = 0; d < dim - 1; ++d)
            {
                first[d] = scale * index[d];
            }
            detail::predict_rows<n_fine_rows_per_direction, radius>(dest,
                                                                    src,
                                                                    level + n_fine_rows_per_direction - 1,
                                                                    scale * i.start,
                                                                    scale * i.end,
                                                                    first);
        }
    };

    template <std::size_t dim, class TInterval>
    class variadic_prediction_op : public field_operator_base<dim, TInterval>
    {
      public:

        INIT_OPERATOR(variadic_prediction_op)

        template <std::size_t d, std::size_t order, bool dest_on_level>
        SAMURAI_INLINE void operator()(Dim<d>, std::integral_constant<std::size_t, order>, std::integral_constant<bool, dest_on_level>) const
        {
        }

        template <std::size_t order, bool dest_on_level, class Head, class... Tail>
        SAMURAI_INLINE void operator()(Dim<dim>,
                                       std::integral_constant<std::size_t, order> o,
                                       std::integral_constant<bool, dest_on_level> dest,
                                       Head& source,
                                       Tail&... sources) const
        {
            prediction_op<dim, interval_t>(level, i, index)(Dim<dim>{}, source, source, o, dest);
            this->operator()(Dim<dim>{}, o, dest, sources...);
        }
    };

    // Tuple-based prediction: predicts pairs (dest, src) given as two tuples
    // in a single traversal of the interval set.
    template <std::size_t dim, class TInterval>
    class tuple_prediction_op : public field_operator_base<dim, TInterval>
    {
      public:

        INIT_OPERATOR(tuple_prediction_op)

        // Predict one (dest, src) field pair over the current interval.
        // Uses the base prediction_op for each pair.
        template <std::size_t order, bool dest_on_level, class Dest, class Src>
        SAMURAI_INLINE void predict_one(Dest& dest, const Src& src) const
        {
            prediction_op<dim, interval_t>(
                level,
                i,
                index)(Dim<dim>{}, dest, src, std::integral_constant<std::size_t, order>{}, std::integral_constant<bool, dest_on_level>{});
        }

        // nD entry point: walk the (dest, src) pairs inside the two tuples.
        // The first_field argument is only used as a type carrier for `dim`
        // and `mesh_t` by the enclosing field_operator_function.
        template <std::size_t order, bool dest_on_level, class Dsts, class Srcs, class FirstField>
        SAMURAI_INLINE void operator()(Dim<dim>,
                                       std::integral_constant<std::size_t, order>,
                                       std::integral_constant<bool, dest_on_level>,
                                       Dsts& dests,
                                       const Srcs& srcs,
                                       const FirstField&) const
        {
            std::apply(
                [&](auto&... dest)
                {
                    std::apply(
                        [&](auto&... src)
                        {
                            ((predict_one<order, dest_on_level>(dest, src)), ...);
                        },
                        srcs);
                },
                dests);
        }
    };

    template <std::size_t order, bool dest_on_level, class... T>
    SAMURAI_INLINE auto variadic_prediction(T&&... fields)
    {
        return make_field_operator_function<variadic_prediction_op>(std::integral_constant<std::size_t, order>{},
                                                                    std::integral_constant<bool, dest_on_level>{},
                                                                    std::forward<T>(fields)...);
    }

    template <std::size_t order, bool dest_on_level, class T>
    SAMURAI_INLINE auto prediction(T& field)
    {
        return make_field_operator_function<prediction_op>(field,
                                                           field,
                                                           std::integral_constant<std::size_t, order>{},
                                                           std::integral_constant<bool, dest_on_level>{});
    }

    template <std::size_t order, bool dest_on_level, class DEST, class SRC>
    SAMURAI_INLINE auto prediction(DEST& field_dest, const SRC& field_src)
    {
        return make_field_operator_function<prediction_op>(field_dest,
                                                           field_src,
                                                           std::integral_constant<std::size_t, order>{},
                                                           std::integral_constant<bool, dest_on_level>{});
    }

    // Predict a tuple of destination fields from a tuple of source fields,
    // every pair in a single traversal of the interval set.
    //
    // The first field of dests is passed as an extra argument to
    // make_field_operator_function so that detail::compute_dim<CT...>() and
    // detail::extract_mesh() can find the dimension and the mesh from the
    // argument types (the plain std::tuple arguments carry neither).
    template <std::size_t order, bool dest_on_level, class DestTuple, class SrcTuple>
        requires(!field_like<std::remove_cvref_t<DestTuple>> && !field_like<std::remove_cvref_t<SrcTuple>>)
    SAMURAI_INLINE auto prediction(DestTuple&& dests, SrcTuple&& srcs)
    {
        constexpr std::size_t n = std::tuple_size_v<std::remove_cvref_t<DestTuple>>;
        static_assert(n == std::tuple_size_v<std::remove_cvref_t<SrcTuple>>,
                      "prediction(tuples): the dest and src tuples must contain the same number of fields");
        return make_field_operator_function<tuple_prediction_op>(std::integral_constant<std::size_t, order>{},
                                                                 std::integral_constant<bool, dest_on_level>{},
                                                                 dests,
                                                                 srcs,
                                                                 std::get<0>(dests));
    }
}
