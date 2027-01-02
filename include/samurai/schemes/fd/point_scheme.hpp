// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/format.h>
#include <xtensor/containers/xfixed.hpp>

#include "../../algorithm.hpp"
#include "../../stencil.hpp"
#include "../../subset/node.hpp"
#include "point_mesh.hpp"
#include "point_mr.hpp"

namespace samurai::fd
{
    /**
     * @brief A finite-difference operator on a point-centred mesh, described
     * by a stencil and a function of the stencil values.
     *
     * At a real point of level l, the operator reads the points
     * `point + stencil[k]` of the same level l and calls
     * `function(out, values, h)`, where `values[k]` is the value at
     * `point + stencil[k]`, `h` the spacing of level l, and `out` receives
     * the result. The function works on whole intervals: `out` and
     * `values[k]` are array views, and the body is an expression such as
     * `out = a * (values[0] - values[1]) / h;`. Assigning to `out` inside the
     * function evaluates the expression while `h` and the views are alive;
     * returning an expression that refers to `h` would leave it dangling.
     *
     * Level jumps: a stencil point of the same level is always stored, as a
     * real point, an injected copy of a finer real point, or a predicted
     * ghost interpolated from the level below at the order of the mesh
     * (2 * prediction_stencil_radius). The mesh guarantees it for every
     * stencil within its stencil_radius, and its graduation guarantees that a
     * ghost is predicted from known points only. Applying the operator
     * updates the ghosts first.
     *
     * The operator is applied at the real points whose whole stencil lies in
     * the domain (its interior). The other real points are boundary points:
     * the operator is zero there and impose_dirichlet sets their value.
     */
    template <std::size_t stencil_size, std::size_t dim, class Function>
    class PointScheme
    {
      public:

        using stencil_t = Stencil<stencil_size, dim>;

        PointScheme(std::string name, const stencil_t& stencil, Function function)
            : m_name(std::move(name))
            , m_stencil(stencil)
            , m_function(std::move(function))
        {
            for (std::size_t k = 0; k < stencil_size; ++k)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    m_radius = std::max(m_radius, static_cast<std::size_t>(std::abs(m_stencil(k, d))));
                }
            }
        }

        const std::string& name() const
        {
            return m_name;
        }

        const stencil_t& stencil() const
        {
            return m_stencil;
        }

        /// Largest offset of the stencil in any direction.
        std::size_t radius() const
        {
            return m_radius;
        }

        /// The domain points of `level` whose whole stencil lies in the domain.
        template <class Mesh>
        auto interior(const Mesh& mesh, std::size_t level) const
        {
            using lca_type = typename Mesh::lca_type;
            using value_t  = typename Mesh::value_t;

            lca_type interior = mesh.domain(level);
            for (std::size_t k = 0; k < stencil_size; ++k)
            {
                // p is kept when p + stencil[k] is a domain point
                xt::xtensor_fixed<value_t, xt::xshape<dim>> shift;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    shift[d] = -m_stencil(k, d);
                }
                interior = lca_type(intersection(interior, translate(mesh.domain(level), shift)), mesh.origin_point(), mesh.scaling_factor());
            }
            return interior;
        }

        /**
         * @brief Applies the operator to `u` and returns the result as a new
         * field on the same mesh, zero on the boundary points.
         */
        template <class Field>
        auto operator()(Field& u) const
        {
            using mesh_t = typename Field::mesh_t;
            static_assert(mesh_t::dim == dim, "the stencil and the mesh have different dimensions");

            auto& mesh = u.mesh();
            if (m_radius > mesh_t::config_t::stencil_radius)
            {
                throw std::runtime_error(fmt::format("{}: the stencil radius {} exceeds the stencil_radius {} of the mesh",
                                                     m_name,
                                                     m_radius,
                                                     mesh_t::config_t::stencil_radius));
            }

            update_ghosts(u);
            auto result = make_scalar_field<double>(fmt::format("{}({})", m_name, u.name()), mesh, 0.);
            for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
            {
                const typename mesh_t::lca_type updated(intersection(mesh[mesh_t::mesh_id_t::cells][level], interior(mesh, level)),
                                                        mesh.origin_point(),
                                                        mesh.scaling_factor());
                const double h = mesh.cell_length(level);
                for_each_interval(updated,
                                  [&](std::size_t, const auto& i, const auto& index)
                                  {
                                      auto out = result(level, i, index);
                                      m_function(out, stencil_values(u, level, i, index, std::make_index_sequence<stencil_size>{}), h);
                                  });
            }
            return result;
        }

      private:

        template <class Field, class Interval, class Index, std::size_t... k>
        auto stencil_values(const Field& u, std::size_t level, const Interval& i, const Index& index, std::index_sequence<k...>) const
        {
            const auto value_at = [&](std::size_t s)
            {
                auto shifted = index;
                for (std::size_t d = 1; d < dim; ++d)
                {
                    shifted[d - 1] += m_stencil(s, d);
                }
                return u(level, i + m_stencil(s, 0), shifted);
            };
            return std::array{value_at(k)...};
        }

        std::string m_name;
        stencil_t m_stencil;
        Function m_function;
        std::size_t m_radius = 0;
    };

    /**
     * @brief Builds a finite-difference operator from a stencil and a
     * function of the stencil values and the spacing (see PointScheme).
     */
    template <std::size_t stencil_size, std::size_t dim, class Function>
    auto make_point_scheme(std::string name, const Stencil<stencil_size, dim>& stencil, Function&& function)
    {
        return PointScheme<stencil_size, dim, std::decay_t<Function>>(std::move(name), stencil, std::forward<Function>(function));
    }

    /**
     * @brief Sets the real points of `u` outside the interior of `scheme` to
     * g(x): the Dirichlet data on the boundary points the scheme does not
     * update.
     */
    template <class Field, class Scheme, class Func>
    void impose_dirichlet(Field& u, const Scheme& scheme, Func&& g)
    {
        using mesh_t   = typename Field::mesh_t;
        using lca_type = typename mesh_t::lca_type;

        const auto& mesh      = u.mesh();
        const auto& reference = mesh[mesh_t::mesh_id_t::reference];
        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            const lca_type boundary(difference(mesh[mesh_t::mesh_id_t::cells][level], scheme.interior(mesh, level)),
                                    mesh.origin_point(),
                                    mesh.scaling_factor());
            const double h = mesh.cell_length(level);
            detail::for_each_point<mesh_t>(boundary,
                                           [&](const auto& point)
                                           {
                                               xt::xtensor_fixed<double, xt::xshape<mesh_t::dim>> x;
                                               for (std::size_t d = 0; d < mesh_t::dim; ++d)
                                               {
                                                   x[d] = mesh.origin_point()[d] + h * static_cast<double>(point[d]);
                                               }
                                               u.array()[static_cast<std::size_t>(reference.get_index(level, point))] = g(x);
                                           });
        }
    }

} // namespace samurai::fd
