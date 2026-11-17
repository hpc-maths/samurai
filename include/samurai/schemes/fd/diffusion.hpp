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
#include "scheme_base.hpp"

namespace samurai::fd
{
    /**
     * @brief Domain points where the 5-point (2d + 1 in dimension d) Laplacian
     * applies: every point but the boundary ones.
     */
    template <class Mesh>
    auto laplacian_interior(const Mesh& mesh, std::size_t level)
    {
        return centred_interior(mesh, level, 1);
    }

    /**
     * @brief Sets the real boundary points of `u` to g(x) (Dirichlet data).
     */
    template <class Field, class Func>
    void impose_boundary(Field& u, Func&& g)
    {
        impose_outside(
            u,
            [&](std::size_t level)
            {
                return laplacian_interior(u.mesh(), level);
            },
            g);
    }

    /**
     * @brief One explicit Euler step of du/dt = nu * Laplacian(u) with the
     * second-order centred Laplacian, applied at every real point except the
     * boundary.
     *
     * By default a coarse point uses the finest spacing, with its neighbours
     * read from the multiresolution reconstruction (see StencilLevel).
     * Stability requires dt <= h^2 / (2 * dim * nu) with h the finest spacing.
     * `u` must have its ghosts up to date; only the real interior points of
     * `unp1` are written.
     */
    template <class Field>
    void diffusion_step(const Field& u, Field& unp1, double nu, double dt, StencilLevel stencil_level = StencilLevel::max_level)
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
            const lca_type updated(intersection(mesh[mesh_t::mesh_id_t::cells][level], laplacian_interior(mesh, level)),
                                   mesh.origin_point(),
                                   mesh.scaling_factor());

            if (level == max_level || stencil_level == StencilLevel::point_level)
            {
                const double h     = mesh.cell_length(level);
                const double ratio = nu * dt / (h * h);
                for_each_interval(updated,
                                  [&](std::size_t, const auto& i, const auto& index)
                                  {
                                      xt::xtensor<double, 1> laplacian = -2. * static_cast<double>(d) * u(level, i, index);
                                      laplacian += u(level, i + 1, index) + u(level, i - 1, index);
                                      for (std::size_t dir = 1; dir < d; ++dir)
                                      {
                                          auto up   = index;
                                          auto down = index;
                                          up[dir - 1] += 1;
                                          down[dir - 1] -= 1;
                                          laplacian += u(level, i, up) + u(level, i, down);
                                      }
                                      unp1(level, i, index) = u(level, i, index) + ratio * laplacian;
                                  });
            }
            else
            {
                const double h     = mesh.cell_length(max_level);
                const double ratio = nu * dt / (h * h);
                detail::for_each_point<mesh_t>(updated,
                                               [&](const auto& point)
                                               {
                                                   const auto storage          = static_cast<std::size_t>(reference.get_index(level, point));
                                                   const double centre         = u.array()[storage];
                                                   point_coords_t<mesh_t> fine = point * (value_t{1} << (max_level - level));
                                                   double laplacian            = -2. * static_cast<double>(d) * centre;
                                                   for (std::size_t dir = 0; dir < d; ++dir)
                                                   {
                                                       for (const value_t s : {value_t{-1}, value_t{1}})
                                                       {
                                                           fine[dir] += s;
                                                           laplacian += reconstructed_value(u, max_level, fine, cache);
                                                           fine[dir] -= s;
                                                       }
                                                   }
                                                   unp1.array()[storage] = centre + ratio * laplacian;
                                               });
            }
        }
    }

} // namespace samurai::fd
