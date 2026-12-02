// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>

#include "../operators_base.hpp"
#include "../static_algorithm.hpp"
#include "../tables/cell_ref.hpp"

namespace samurai
{
    /////////////////////////
    // projection operator //
    /////////////////////////

    namespace detail
    {
        // Field projection of one cell: `cell` of `dest` gets the mean of its
        // 2^dim children in `src`, the cells c and c + 1 for each c of
        // `first_children`, one per row of children. The sum is kept in double
        // whatever the value type of the fields.
        template <std::size_t dim, class Dest, class Src, std::size_t n_rows>
        SAMURAI_INLINE void project_cell(Dest& dest, CellRef cell, const Src& src, const std::array<std::size_t, n_rows>& first_children)
        {
            constexpr double inv = 1.0 / static_cast<double>(std::size_t{1} << dim);
            if constexpr (Src::is_scalar)
            {
                const double sum = std::accumulate(first_children.begin(),
                                                   first_children.end(),
                                                   0.,
                                                   [&](double partial, std::size_t c)
                                                   {
                                                       return partial + (src[CellRef{c}] + src[CellRef{c + 1}]);
                                                   });
                dest[cell]       = static_cast<typename Dest::value_type>(sum * inv);
            }
            else
            {
                CellValue<double, Src::n_comp> zero;
                zero.values.fill(0);
                const auto sum = std::accumulate(first_children.begin(),
                                                 first_children.end(),
                                                 zero,
                                                 [&](CellValue<double, Src::n_comp> partial, std::size_t c)
                                                 {
                                                     partial += src[CellRef{c}] + src[CellRef{c + 1}];
                                                     return partial;
                                                 });
                dest[cell]     = sum * inv;
            }
        }

        // The storage index of the first child of the first cell of each row
        // of children of the interval `i` of `level`, in the order of
        // static_nested_loop.
        template <std::size_t dim, class Mesh, class Interval, class Index>
        SAMURAI_INLINE auto first_children_of(const Mesh& mesh, std::size_t level, const Interval& i, const Index& index)
        {
            std::array<std::size_t, std::size_t{1} << (dim - 1)> first_children;
            if constexpr (dim == 1)
            {
                first_children[0] = memory_offset(mesh, {level + 1, 2 * i.start});
            }
            else
            {
                std::size_t r = 0;
                static_nested_loop<dim - 1, 0, 2>(
                    [&](const auto& stencil)
                    {
                        first_children[r++] = memory_offset(mesh, {level + 1, 2 * i.start, 2 * index + stencil});
                    });
            }
            return first_children;
        }

        // Field projection of `n_cells` consecutive cells from `first_cell`,
        // whose first children are `first_children` (see first_children_of).
        template <std::size_t dim, class Dest, class Src, std::size_t n_rows>
        SAMURAI_INLINE void project_cells(Dest& dest,
                                          std::size_t first_cell,
                                          const Src& src,
                                          const std::array<std::size_t, n_rows>& first_children,
                                          std::size_t n_cells)
        {
            static_assert(Dest::n_comp == Src::n_comp, "Source and destination fields must have the same number of components");
            for (std::size_t ii = 0; ii < n_cells; ++ii)
            {
                std::array<std::size_t, n_rows> children;
                std::transform(first_children.begin(),
                               first_children.end(),
                               children.begin(),
                               [ii](std::size_t c)
                               {
                                   return c + 2 * ii;
                               });
                project_cell<dim>(dest, CellRef{first_cell + ii}, src, children);
            }
        }
    }

    template <std::size_t dim, class TInterval>
    class projection_op_ : public field_operator_base<dim, TInterval>
    {
      public:

        INIT_OPERATOR(projection_op_)

        template <class DEST, class SRC>
        SAMURAI_INLINE void operator()(Dim<dim>, DEST& dest, const SRC& src) const
        {
            detail::project_cells<dim>(dest,
                                       memory_offset(dest.mesh(), {level, i.start, index}),
                                       src,
                                       detail::first_children_of<dim>(src.mesh(), level, i, index),
                                       static_cast<std::size_t>(i.size()));
        }
    };

    template <std::size_t dim, class TInterval>
    class variadic_projection_op_ : public field_operator_base<dim, TInterval>
    {
      public:

        INIT_OPERATOR(variadic_projection_op_)

        template <std::size_t d>
        SAMURAI_INLINE void operator()(Dim<d>) const
        {
        }

        template <class Head, class... Tail>
        SAMURAI_INLINE void operator()(Dim<1>, Head& source, Tail&... sources) const
        {
            projection_op_<dim, interval_t>(level, i)(Dim<1>{}, source, source);
            this->operator()(Dim<1>{}, sources...);
        }

        template <class Head, class... Tail>
        SAMURAI_INLINE void operator()(Dim<2>, Head& source, Tail&... sources) const
        {
            projection_op_<dim, interval_t>(level, i, j)(Dim<2>{}, source, source);
            this->operator()(Dim<2>{}, sources...);
        }

        template <class Head, class... Tail>
        SAMURAI_INLINE void operator()(Dim<3>, Head& source, Tail&... sources) const
        {
            projection_op_<dim, interval_t>(level, i, j, k)(Dim<3>{}, source, source);
            this->operator()(Dim<3>{}, sources...);
        }
    };

    // Tuple-based projection: projects pairs (dest, src) given as two tuples
    // in a single traversal of the interval set.
    template <std::size_t dim, class TInterval>
    class tuple_projection_op_ : public field_operator_base<dim, TInterval>
    {
      public:

        INIT_OPERATOR(tuple_projection_op_)

        // Offset of the first cell of the current interval, for the given mesh.
        template <class Mesh>
        SAMURAI_INLINE std::size_t cell_offset(const Mesh& mesh) const
        {
            if constexpr (dim == 1)
            {
                return memory_offset(mesh, {level, i.start});
            }
            else
            {
                return memory_offset(mesh, {level, i.start, index});
            }
        }

        // nD entry point: walk the (dest, src) pairs inside the two tuples.
        // The first_field argument is only used as a type carrier for `dim`
        // and `mesh_t` by the enclosing field_operator_function.
        template <class Dsts, class Srcs, class FirstField>
        SAMURAI_INLINE void operator()(Dim<dim>, Dsts& dests, const Srcs& srcs, const FirstField&) const
        {
            const std::size_t first_cell = cell_offset(std::get<0>(dests).mesh());
            const auto first_children    = detail::first_children_of<dim>(std::get<0>(srcs).mesh(), level, i, index);
            const auto n_cells           = static_cast<std::size_t>(i.size());

            std::apply(
                [&](auto&... dest)
                {
                    std::apply(
                        [&](auto&... src)
                        {
                            (detail::project_cells<dim>(dest, first_cell, src, first_children, n_cells), ...);
                        },
                        srcs);
                },
                dests);
        }
    };

    template <class T>
    SAMURAI_INLINE auto projection(T&& field)
    {
        return make_field_operator_function<projection_op_>(std::forward<T>(field), std::forward<T>(field));
    }

    template <class... T>
    SAMURAI_INLINE auto variadic_projection(T&&... fields)
    {
        return make_field_operator_function<variadic_projection_op_>(std::forward<T>(fields)...);
    }

    template <class T1, class T2>
    SAMURAI_INLINE auto projection(T1&& field_dest, T2&& field_src)
    {
        return make_field_operator_function<projection_op_>(std::forward<T1>(field_dest), std::forward<T2>(field_src));
    }

    // Project a tuple of destination fields from a tuple of source fields,
    // every pair in a single traversal of the interval set.
    //
    // The first field of dests is passed as an extra argument to
    // make_field_operator_function so that detail::compute_dim<CT...>() and
    // detail::extract_mesh() can find the dimension and the mesh from the
    // argument types (the plain std::tuple arguments carry neither).
    template <class DestTuple, class SrcTuple>
        requires(!field_like<std::remove_cvref_t<DestTuple>> && !field_like<std::remove_cvref_t<SrcTuple>>)
    SAMURAI_INLINE auto projection(DestTuple&& dests, SrcTuple&& srcs)
    {
        constexpr std::size_t n = std::tuple_size_v<std::remove_cvref_t<DestTuple>>;
        static_assert(n == std::tuple_size_v<std::remove_cvref_t<SrcTuple>>,
                      "projection(tuples): the dest and src tuples must contain the same number of fields");
        return make_field_operator_function<tuple_projection_op_>(dests, srcs, std::get<0>(dests));
    }
}
