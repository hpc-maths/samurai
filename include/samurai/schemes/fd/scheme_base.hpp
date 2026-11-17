// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>

#include <xtensor/containers/xfixed.hpp>

#include "../../subset/node.hpp"
#include "point_mesh.hpp"
#include "point_mr.hpp"

namespace samurai::fd
{
    /**
     * @brief Spacing a scheme uses at a real point.
     *
     * - `max_level`: the spacing of the finest level, whatever the level of
     *   the point. The neighbours are read from the multiresolution
     *   reconstruction (Harten's local reconstruction), so the adaptive scheme
     *   stays within O(epsilon) of the same scheme on the uniform finest grid.
     * - `point_level`: the spacing of the point's own level, with its
     *   neighbours on that level. Cheaper, but a coarse point then carries the
     *   truncation error of the coarse grid, which epsilon does not control
     *   unless the scheme is at least as accurate as the prediction.
     */
    enum class StencilLevel
    {
        max_level,
        point_level
    };

    /**
     * @brief Domain points of `level` farther than `radius` from the boundary
     * in every direction: where a centred stencil of that radius can be
     * applied.
     */
    template <class Mesh>
    auto centred_interior(const Mesh& mesh, std::size_t level, std::size_t radius)
    {
        return typename Mesh::lca_type(contract(mesh.domain(level), radius), mesh.origin_point(), mesh.scaling_factor());
    }

    /**
     * @brief Calls func(level, point, coordinates) for each real point outside
     * interior(level), the set of points a scheme updates.
     */
    template <class Mesh, class Interior, class Func>
    void for_each_real_point_outside(const Mesh& mesh, Interior&& interior, Func&& func)
    {
        using lca_type = typename Mesh::lca_type;
        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            const lca_type outside(difference(mesh[Mesh::mesh_id_t::cells][level], interior(level)), mesh.origin_point(), mesh.scaling_factor());
            const double h = mesh.cell_length(level);
            detail::for_each_point<Mesh>(outside,
                                         [&](const auto& point)
                                         {
                                             xt::xtensor_fixed<double, xt::xshape<Mesh::dim>> x;
                                             for (std::size_t d = 0; d < Mesh::dim; ++d)
                                             {
                                                 x[d] = mesh.origin_point()[d] + h * static_cast<double>(point[d]);
                                             }
                                             func(level, point, x);
                                         });
        }
    }

    /**
     * @brief Sets the real points of `u` outside interior(level) to g(x): the
     * Dirichlet data on the boundary points a scheme does not update.
     */
    template <class Field, class Interior, class Func>
    void impose_outside(Field& u, Interior&& interior, Func&& g)
    {
        const auto& mesh      = u.mesh();
        const auto& reference = mesh[Field::mesh_t::mesh_id_t::reference];
        for_each_real_point_outside(mesh,
                                    interior,
                                    [&](std::size_t level, const auto& point, const auto& x)
                                    {
                                        u.array()[static_cast<std::size_t>(reference.get_index(level, point))] = g(x);
                                    });
    }

} // namespace samurai::fd
