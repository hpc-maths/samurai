// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <span>

#include "../../algorithm/ghost_entries.hpp"
#include "../../algorithm/update.hpp"
#include "../../field.hpp"
#include "../../timers.hpp"
#include "basis.hpp"

// Multiresolution of a discontinuous Galerkin field: the L2 projection of the children on their
// parent, the prolongation of a parent to its children, and the ghosts.
//
// The prolongation reads the parent alone and is exact, so the prediction stencil has radius 0:
// build the mesh with samurai::mesh_config<dim, 0>.
namespace samurai::dg
{
    /// A field of discontinuous Galerkin coefficients, one component per mode.
    template <std::size_t degree, class Mesh>
    auto make_field(const std::string& name, Mesh& mesh)
    {
        return make_vector_field<double, n_modes<Mesh::dim, degree>>(name, mesh);
    }

    template <std::size_t degree, class Field>
    concept dg_field = Field::n_comp == n_modes<Field::dim, degree>;

    namespace detail
    {
        /// Calls f(child, first_child, offset) for the 2^dim children of the cells of the row `i` of
        /// `level`: `first_child` is the storage index of this child for the first cell of the row; the one
        /// of the cell ii of the row is first_child + 2 ii.
        template <class Mesh, class Interval, class Index, class Func>
        void for_each_child(const Mesh& mesh, std::size_t level, const Interval& i, const Index& index, Func&& f)
        {
            constexpr std::size_t dim = Mesh::dim;
            const auto rows           = samurai::detail::first_children_of<dim>(mesh, level, i, index);
            std::size_t r             = 0;
            // the order of first_children_of
            static_nested_loop<dim - 1, 0, 2>(
                [&](const auto& stencil)
                {
                    std::array<std::size_t, dim> child;
                    for (std::size_t d = 1; d < dim; ++d)
                    {
                        child[d] = static_cast<std::size_t>(stencil[d - 1]);
                    }
                    for (std::size_t c = 0; c < 2; ++c)
                    {
                        child[0] = c;
                        f(child, rows[r] + c);
                    }
                    ++r;
                });
        }

        /// dest = L2 projection of src on the cells of the row `i` of `level`, from their children.
        template <std::size_t degree, class Dest, class Src, class Interval, class Index>
        void project_row(Dest& dest, const Src& src, std::size_t level, const Interval& i, const Index& index)
        {
            constexpr std::size_t n = Src::n_comp;
            const std::size_t first = memory_offset(dest.mesh(), {level, i.start, index});
            std::fill_n(dest.data() + first * n, i.size() * n, 0.);
            for_each_child(src.mesh(),
                           level,
                           i,
                           index,
                           [&](const auto& child, std::size_t first_child)
                           {
                               std::array<double, n> part;
                               for (std::size_t ii = 0; ii < i.size(); ++ii)
                               {
                                   restrict_from_child<degree>(child, src.data() + (first_child + 2 * ii) * n, part.data());
                                   double* to = dest.data() + (first + ii) * n;
                                   for (std::size_t m = 0; m < n; ++m)
                                   {
                                       to[m] += part[m];
                                   }
                               }
                           });
        }

        /// dest = src on the children of the cells of the row `i` of `level`.
        template <std::size_t degree, class Dest, class Src, class Interval, class Index>
        void prolongate_row(Dest& dest, const Src& src, std::size_t level, const Interval& i, const Index& index)
        {
            constexpr std::size_t n = Src::n_comp;
            const std::size_t first = memory_offset(src.mesh(), {level, i.start, index});
            for_each_child(dest.mesh(),
                           level,
                           i,
                           index,
                           [&](const auto& child, std::size_t first_child)
                           {
                               for (std::size_t ii = 0; ii < i.size(); ++ii)
                               {
                                   prolongate<degree>(child, src.data() + (first + ii) * n, dest.data() + (first_child + 2 * ii) * n);
                               }
                           });
        }
    }

    /// Fills the ghosts of `u` that lie in the domain, and their periodic images: a ghost covered by
    /// finer cells is the L2 projection of them, a ghost inside a coarser cell is its exact prolongation.
    /// The ghosts outside a boundary are not filled.
    template <std::size_t degree, class Field>
        requires dg_field<degree, Field>
    void update_ghosts(Field& u)
    {
        constexpr std::size_t dim = Field::dim;
        constexpr std::size_t n   = Field::n_comp;
        ScopedTimer timer("ghost update");

        const auto& mesh = u.mesh();
        samurai::detail::PlanBuffers<double> buffers;

        const auto exchange = [&](std::size_t level)
        {
            samurai::detail::exchange_subdomains_merged(buffers, level, u);
            update_ghost_periodic(level, u);
        };

        const auto projected = samurai::detail::field_projection_table<dim>();
        const auto predicted = samurai::detail::field_prediction_table<dim, 0>();

        for (std::size_t level = mesh.max_level() + 1; level-- > 0;)
        {
            exchange(level);
            if (level > 0)
            {
                samurai::detail::for_each_table_entry(
                    mesh,
                    projected(level - 1),
                    [&](const auto& row, std::span<const std::size_t> pool)
                    {
                        constexpr std::size_t n_rows = std::size_t{1} << (dim - 1);
                        const auto starts            = samurai::detail::run_starts<1 + n_rows>(row, pool);
                        std::array<double, n> part;
                        for (std::size_t ii = 0; ii < row.len; ++ii)
                        {
                            double* to = u.data() + (starts[0] + ii) * n;
                            std::fill_n(to, n, 0.);
                            std::size_t r = 0;
                            static_nested_loop<dim - 1, 0, 2>(
                                [&](const auto& stencil)
                                {
                                    std::array<std::size_t, dim> child;
                                    for (std::size_t d = 1; d < dim; ++d)
                                    {
                                        child[d] = static_cast<std::size_t>(stencil[d - 1]);
                                    }
                                    ++r;
                                    for (std::size_t c = 0; c < 2; ++c)
                                    {
                                        child[0] = c;
                                        restrict_from_child<degree>(child, u.data() + (starts[r] + 2 * ii + c) * n, part.data());
                                        for (std::size_t m = 0; m < n; ++m)
                                        {
                                            to[m] += part[m];
                                        }
                                    }
                                });
                        }
                    });
            }
        }

        for (std::size_t level = 1; level <= mesh.max_level(); ++level)
        {
            samurai::detail::for_each_table_entry(
                mesh,
                predicted(level),
                [&](const auto& row, std::span<const std::size_t> pool)
                {
                    const auto starts = samurai::detail::run_starts<2>(row, pool);
                    std::array<std::size_t, dim> child;
                    for (std::size_t d = 1; d < dim; ++d)
                    {
                        child[d] = static_cast<std::size_t>(row.first[d] & 1);
                    }
                    const auto odd = static_cast<std::size_t>(row.first[0] & 1);
                    for (std::size_t ii = 0; ii < row.len; ++ii)
                    {
                        child[0] = (odd + ii) & 1;
                        prolongate<degree>(child, u.data() + (starts[1] + (odd + ii) / 2) * n, u.data() + (starts[0] + ii) * n);
                    }
                });
            exchange(level);
        }
        u.ghosts_updated() = true;
    }
}
