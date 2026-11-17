// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

#include <xtensor/containers/xfixed.hpp>

#include "../../algorithm.hpp"
#include "interpolatory_prediction.hpp"
#include "point_mesh.hpp"

namespace samurai::fd
{
    /**
     * Multiresolution operations on a scalar field defined on a point-centred
     * mesh: field injection, interpolatory prediction and details.
     *
     * The point kernels work one point at a time through the storage index.
     * They favour clarity over speed: interval kernels will replace them once
     * the representation is validated.
     */

    template <class Mesh>
    using point_coords_t = xt::xtensor_fixed<typename Mesh::value_t, xt::xshape<Mesh::dim>>;

    /**
     * @brief Interpolatory prediction at a point of `level` from the values
     * of `level - 1`, read through `coarse_value(coarse_point)`.
     *
     * In each direction, an even coordinate 2k reads the coarse coordinate k
     * and an odd coordinate 2k+1 the interpolation stencil of
     * odd_point_stencil; the prediction is their tensor product.
     */
    template <class Mesh, class CoarseValue>
    double interpolate_from_coarse(const Mesh& mesh, std::size_t level, const point_coords_t<Mesh>& point, CoarseValue&& coarse_value)
    {
        static constexpr std::size_t d = Mesh::dim;
        static constexpr auto order    = Mesh::config_t::prediction_order;
        using value_t                  = typename Mesh::value_t;

        // per direction: first coarse coordinate, number of points, weights
        std::array<value_t, d> first{};
        std::array<std::size_t, d> count{};
        std::array<std::array<double, order>, d> weights{};
        for (std::size_t dir = 0; dir < d; ++dir)
        {
            const value_t c = point[dir];
            if ((c & 1) == 0)
            {
                first[dir]      = c >> 1;
                count[dir]      = 1;
                weights[dir][0] = 1.;
            }
            else
            {
                const auto stencil = odd_point_stencil<order>(c >> 1, 0, mesh.last_index(level - 1, dir));
                first[dir]         = stencil.first;
                count[dir]         = order;
                weights[dir]       = stencil.weights;
            }
        }

        // tensor product over the directions, as an odometer
        double value = 0;
        std::array<std::size_t, d> m{};
        point_coords_t<Mesh> coarse;
        while (true)
        {
            double w = 1.;
            for (std::size_t dir = 0; dir < d; ++dir)
            {
                coarse[dir] = first[dir] + static_cast<value_t>(m[dir]);
                w *= weights[dir][m[dir]];
            }
            value += w * coarse_value(coarse);

            std::size_t dir = 0;
            while (dir < d && ++m[dir] == count[dir])
            {
                m[dir] = 0;
                ++dir;
            }
            if (dir == d)
            {
                break;
            }
        }
        return value;
    }

    /**
     * @brief Value of the interpolatory prediction at a point of `level`,
     * computed from the stored points of `level - 1`, which must be known
     * (real or injected) and up to date.
     */
    template <class Field>
    double predicted_value(const Field& field, std::size_t level, const point_coords_t<typename Field::mesh_t>& point)
    {
        const auto& mesh      = field.mesh();
        const auto& reference = mesh[Field::mesh_t::mesh_id_t::reference];
        return interpolate_from_coarse(mesh,
                                       level,
                                       point,
                                       [&](const auto& coarse)
                                       {
                                           return field.array()[static_cast<std::size_t>(reference.get_index(level - 1, coarse))];
                                       });
    }

    /**
     * @brief Detail of a point of `level`: its value minus its predicted value.
     * Zero for a point whose coordinates are all even.
     */
    template <class Field>
    double point_detail(const Field& field, std::size_t level, const point_coords_t<typename Field::mesh_t>& point)
    {
        const auto& reference = field.mesh()[Field::mesh_t::mesh_id_t::reference];
        return field.array()[static_cast<std::size_t>(reference.get_index(level, point))] - predicted_value(field, level, point);
    }

    namespace detail
    {
        template <class Mesh, class Func>
        void for_each_point(const typename Mesh::lca_type& lca, Func&& func)
        {
            point_coords_t<Mesh> point;
            for_each_interval(lca,
                              [&](std::size_t, const auto& interval, const auto& index)
                              {
                                  for (std::size_t dir = 1; dir < Mesh::dim; ++dir)
                                  {
                                      point[dir] = index[dir - 1];
                                  }
                                  for (auto i = interval.start; i < interval.end; ++i)
                                  {
                                      point[0] = i;
                                      func(point);
                                  }
                              });
        }
    } // namespace detail

    /**
     * @brief Fills the injected and predicted points from the real ones.
     *
     * Field injection runs from the finest level down: an injected point of
     * level l copies the coincident point of level l+1, which is real or
     * already injected. Interpolatory prediction then runs from the coarsest
     * level up: a predicted point of level l reads known points of level l-1
     * only, which the mesh guarantees.
     */
    template <class Field>
    void update_ghosts(Field& field)
    {
        using mesh_t    = typename Field::mesh_t;
        using mesh_id_t = typename mesh_t::mesh_id_t;

        const auto& mesh      = field.mesh();
        const auto& reference = mesh[mesh_id_t::reference];

        for (std::size_t level = mesh.max_level(); level-- > mesh.min_level();)
        {
            detail::for_each_point<mesh_t>(
                mesh[mesh_id_t::injected][level],
                [&](const auto& point)
                {
                    const point_coords_t<mesh_t> fine                                          = point * 2;
                    field.array()[static_cast<std::size_t>(reference.get_index(level, point))] = field.array()[static_cast<std::size_t>(
                        reference.get_index(level + 1, fine))];
                });
        }

        for (std::size_t level = mesh.min_level() + 1; level <= mesh.max_level(); ++level)
        {
            detail::for_each_point<mesh_t>(
                mesh[mesh_id_t::predicted][level],
                [&](const auto& point)
                {
                    field.array()[static_cast<std::size_t>(reference.get_index(level, point))] = predicted_value(field, level, point);
                });
        }
    }

    /**
     * @brief Value of the multiresolution reconstruction at a point of any
     * level up to max_level.
     *
     * A point stored in the mesh (known or predicted) gives its value; any
     * other point is predicted from the level below, recursively. In the
     * directions where the point coincides with a coarser one, the prediction
     * only copies, so a point on an axis through stored points is
     * reconstructed by one-dimensional interpolations along that axis.
     *
     * `cache` holds the values computed so far; reuse it between calls on the
     * same field to share the work.
     */
    template <class Field>
    double
    reconstructed_value(const Field& field,
                        std::size_t level,
                        const point_coords_t<typename Field::mesh_t>& point,
                        std::map<std::pair<std::size_t, std::array<typename Field::mesh_t::value_t, Field::mesh_t::dim>>, double>& cache)
    {
        using mesh_t = typename Field::mesh_t;

        const auto& mesh      = field.mesh();
        const auto& reference = mesh[mesh_t::mesh_id_t::reference];

        if (level <= mesh.max_level() && find(reference[level], point) != -1)
        {
            return field.array()[static_cast<std::size_t>(reference.get_index(level, point))];
        }

        std::array<typename mesh_t::value_t, mesh_t::dim> key_coords;
        for (std::size_t dir = 0; dir < mesh_t::dim; ++dir)
        {
            key_coords[dir] = point[dir];
        }
        const auto key = std::make_pair(level, key_coords);
        if (const auto it = cache.find(key); it != cache.end())
        {
            return it->second;
        }

        assert(level > mesh.min_level() && "the coarsest level stores every domain point");
        const double value = interpolate_from_coarse(mesh,
                                                     level,
                                                     point,
                                                     [&](const auto& coarse)
                                                     {
                                                         return reconstructed_value(field, level - 1, coarse, cache);
                                                     });
        cache.emplace(key, value);
        return value;
    }

    /**
     * @brief Values of a field on every domain point of `level`, stored
     * densely with x running fastest.
     *
     * Where the mesh stores a point at a level, its value is used; elsewhere
     * the value is predicted from the dense values of the level below. On the
     * finest level this is the reconstruction of the multiresolution
     * representation. The field must have its ghosts up to date.
     */
    template <class Field>
    std::vector<double> reconstruct_dense(const Field& field, std::size_t level)
    {
        using mesh_t                   = typename Field::mesh_t;
        static constexpr std::size_t d = mesh_t::dim;

        const auto& mesh      = field.mesh();
        const auto& reference = mesh[mesh_t::mesh_id_t::reference];

        const auto strides = [&](std::size_t l)
        {
            std::array<std::size_t, d + 1> s{};
            s[0] = 1;
            for (std::size_t dir = 0; dir < d; ++dir)
            {
                s[dir + 1] = s[dir] * static_cast<std::size_t>(mesh.last_index(l, dir) + 1);
            }
            return s;
        };
        const auto dense_index = [](const auto& s, const auto& point)
        {
            std::size_t index = 0;
            for (std::size_t dir = 0; dir < d; ++dir)
            {
                index += static_cast<std::size_t>(point[dir]) * s[dir];
            }
            return index;
        };

        std::vector<double> coarse;
        std::vector<double> current;
        for (std::size_t l = mesh.min_level(); l <= level; ++l)
        {
            const auto s        = strides(l);
            const auto s_coarse = l > mesh.min_level() ? strides(l - 1) : s;
            current.assign(s[d], 0.);
            detail::for_each_point<mesh_t>(mesh.domain(l),
                                           [&](const auto& point)
                                           {
                                               double value;
                                               if (l <= mesh.max_level() && find(reference[l], point) != -1)
                                               {
                                                   value = field.array()[static_cast<std::size_t>(reference.get_index(l, point))];
                                               }
                                               else
                                               {
                                                   value = interpolate_from_coarse(mesh,
                                                                                   l,
                                                                                   point,
                                                                                   [&](const auto& c)
                                                                                   {
                                                                                       return coarse[dense_index(s_coarse, c)];
                                                                                   });
                                               }
                                               current[dense_index(s, point)] = value;
                                           });
            std::swap(coarse, current);
        }
        return coarse;
    }

} // namespace samurai::fd
