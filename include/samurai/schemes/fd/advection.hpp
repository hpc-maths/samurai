// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <map>
#include <utility>

#include <xtensor/containers/xtensor.hpp>

#include "../../algorithm.hpp"
#include "../../subset/node.hpp"
#include "point_mesh.hpp"
#include "point_mr.hpp"

namespace samurai::fd
{
    /**
     * @brief Domain points of `level` whose upwind neighbour lies inside the
     * domain in every direction, for the velocity `a`.
     *
     * The other domain points are the inflow boundary: a first-order upwind
     * scheme cannot update them and they carry the Dirichlet data.
     */
    template <class Mesh>
    auto upwind_interior(const Mesh& mesh, std::size_t level, const std::array<double, Mesh::dim>& a)
    {
        using lca_type = typename Mesh::lca_type;
        using value_t  = typename Mesh::value_t;

        lca_type interior = mesh.domain(level);
        for (std::size_t d = 0; d < Mesh::dim; ++d)
        {
            if (a[d] == 0)
            {
                continue;
            }
            // p is kept when p - sign(a) e_d is a domain point
            xt::xtensor_fixed<value_t, xt::xshape<Mesh::dim>> shift;
            shift.fill(0);
            shift[d] = a[d] > 0 ? 1 : -1;
            interior = lca_type(intersection(interior, translate(mesh.domain(level), shift)), mesh.origin_point(), mesh.scaling_factor());
        }
        return interior;
    }

    /**
     * @brief Calls func(level, point, coordinates) for each real point on the
     * inflow boundary of the velocity `a`.
     */
    template <class Mesh, class Func>
    void for_each_inflow_point(const Mesh& mesh, const std::array<double, Mesh::dim>& a, Func&& func)
    {
        using lca_type = typename Mesh::lca_type;
        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            const lca_type inflow(difference(mesh[Mesh::mesh_id_t::cells][level], upwind_interior(mesh, level, a)),
                                  mesh.origin_point(),
                                  mesh.scaling_factor());
            const double h = mesh.cell_length(level);
            detail::for_each_point<Mesh>(inflow,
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
     * @brief Sets the real inflow points of `u` to g(x).
     */
    template <class Field, class Func>
    void impose_inflow(Field& u, const std::array<double, Field::mesh_t::dim>& a, Func&& g)
    {
        const auto& mesh      = u.mesh();
        const auto& reference = mesh[Field::mesh_t::mesh_id_t::reference];
        for_each_inflow_point(mesh,
                              a,
                              [&](std::size_t level, const auto& point, const auto& x)
                              {
                                  u.array()[static_cast<std::size_t>(reference.get_index(level, point))] = g(x);
                              });
    }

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
     * @brief One explicit Euler step of the first-order upwind scheme for
     * du/dt + a . grad u = 0, applied at every real point except the inflow
     * boundary.
     *
     * `u` must have its ghosts up to date; only the real points of `unp1`
     * outside the inflow boundary are written.
     */
    template <class Field>
    void upwind_advection_step(const Field& u,
                               Field& unp1,
                               const std::array<double, Field::mesh_t::dim>& a,
                               double dt,
                               StencilLevel stencil_level = StencilLevel::max_level)
    {
        using mesh_t                   = typename Field::mesh_t;
        using lca_type                 = typename mesh_t::lca_type;
        using value_t                  = typename mesh_t::value_t;
        static constexpr std::size_t d = mesh_t::dim;

        const auto& mesh            = u.mesh();
        const auto& reference       = mesh[mesh_t::mesh_id_t::reference];
        const std::size_t max_level = mesh.max_level();

        // values of the reconstruction, shared by all the points of the step
        std::map<std::pair<std::size_t, std::array<value_t, d>>, double> cache;

        for (std::size_t level = mesh.min_level(); level <= max_level; ++level)
        {
            const lca_type updated(intersection(mesh[mesh_t::mesh_id_t::cells][level], upwind_interior(mesh, level, a)),
                                   mesh.origin_point(),
                                   mesh.scaling_factor());

            if (level == max_level || stencil_level == StencilLevel::point_level)
            {
                const double ratio = dt / mesh.cell_length(level);
                for_each_interval(updated,
                                  [&](std::size_t, const auto& i, const auto& index)
                                  {
                                      xt::xtensor<double, 1> rate = xt::zeros<double>({i.size()});
                                      for (std::size_t dir = 0; dir < d; ++dir)
                                      {
                                          if (a[dir] == 0)
                                          {
                                              continue;
                                          }
                                          const int s = a[dir] > 0 ? 1 : -1;
                                          if (dir == 0)
                                          {
                                              rate += a[dir] * s * (u(level, i, index) - u(level, i - s, index));
                                          }
                                          else
                                          {
                                              auto neighbour = index;
                                              neighbour[dir - 1] -= s;
                                              rate += a[dir] * s * (u(level, i, index) - u(level, i, neighbour));
                                          }
                                      }
                                      unp1(level, i, index) = u(level, i, index) - ratio * rate;
                                  });
            }
            else
            {
                const double ratio = dt / mesh.cell_length(max_level);
                detail::for_each_point<mesh_t>(updated,
                                               [&](const auto& point)
                                               {
                                                   const auto storage  = static_cast<std::size_t>(reference.get_index(level, point));
                                                   const double centre = u.array()[storage];
                                                   point_coords_t<mesh_t> fine = point * (value_t{1} << (max_level - level));
                                                   double rate                 = 0;
                                                   for (std::size_t dir = 0; dir < d; ++dir)
                                                   {
                                                       if (a[dir] == 0)
                                                       {
                                                           continue;
                                                       }
                                                       const int s = a[dir] > 0 ? 1 : -1;
                                                       fine[dir] -= s;
                                                       rate += a[dir] * s * (centre - reconstructed_value(u, max_level, fine, cache));
                                                       fine[dir] += s;
                                                   }
                                                   unp1.array()[storage] = centre - ratio * rate;
                                               });
            }
        }
    }

} // namespace samurai::fd
