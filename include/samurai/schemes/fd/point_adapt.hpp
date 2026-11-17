// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cmath>
#include <cstddef>

#include "../../algorithm.hpp"
#include "../../cell_list.hpp"
#include "../../subset/node.hpp"
#include "../../subset/point_projection.hpp"
#include "point_mesh.hpp"
#include "point_mr.hpp"

namespace samurai::fd
{
    /**
     * @brief Parameters of the adaptation of a point-centred mesh.
     *
     * - `epsilon`: a point whose detail exceeds it is significant;
     * - `safety_radius`: the significant points also keep their neighbours
     *   within this radius on their level, so that a feature moving by less
     *   than one point per step stays resolved;
     * - `refine_factor`: a significant point whose detail exceeds
     *   refine_factor * epsilon also keeps its children on the next level
     *   (Harten's predictive refinement). The factor 2^(order+1) that the
     *   decay of the details of a well-resolved function suggests refines too
     *   late on steep features: the scheme then creates details above epsilon
     *   where the fine points are missing. With the default 2, an advected
     *   front stays within 10 epsilon of the uniform solution over 600 steps
     *   (42 epsilon with 2^(order+1)).
     */
    struct PointAdaptParameters
    {
        double epsilon;
        int safety_radius    = 1;
        double refine_factor = 2;
    };

    namespace detail
    {
        template <std::size_t dim, class Point>
        bool is_odd_point(const Point& point)
        {
            for (std::size_t dir = 0; dir < dim; ++dir)
            {
                if ((point[dir] & 1) != 0)
                {
                    return true;
                }
            }
            return false;
        }
    } // namespace detail

    /**
     * @brief Real points of the mesh that represents `field` within epsilon.
     *
     * Every point that is not on the coarsest level carries one detail, on
     * its own level (the level where one of its coordinates is odd). The
     * points to keep are then closed in one sweep from the finest level down.
     * The known points K_l of level l are:
     * - the significant points of level l, their neighbours within the safety
     *   radius and the children of the strongly significant points of level
     *   l - 1;
     * - the stencil neighbours of those points;
     * - the coincident points of K_{l+1} (the known points form a pyramid);
     * - the prediction support of K_{l+1} and of the points level l+1
     *   predicts, so that every known point has a detail and every ghost a
     *   prediction.
     * On the coarsest level, every domain point is known. A point is real on
     * the finest level that knows it.
     *
     * The field must have its ghosts up to date.
     */
    template <class Field>
    auto adapted_real_points(const Field& field, const PointAdaptParameters& parameters)
    {
        using mesh_t                   = typename Field::mesh_t;
        using ca_type                  = typename mesh_t::ca_type;
        using lca_type                 = typename mesh_t::lca_type;
        using value_t                  = typename mesh_t::value_t;
        static constexpr std::size_t d = mesh_t::dim;

        const auto& mesh           = field.mesh();
        const std::size_t min_lv   = mesh.min_level();
        const std::size_t max_lv   = mesh.max_level();
        const double refine_factor = parameters.refine_factor;

        // significant points, and strongly significant ones (children kept)
        using cl_type    = CellList<d, typename mesh_t::interval_t>;
        using index_yz_t = typename cl_type::lcl_type::index_yz_t;
        cl_type significant;
        cl_type strong;
        for (std::size_t level = min_lv + 1; level <= max_lv; ++level)
        {
            const lca_type known(mesh.known(level), mesh.origin_point(), mesh.scaling_factor());
            detail::for_each_point<mesh_t>(known,
                                           [&](const auto& point)
                                           {
                                               if (!detail::is_odd_point<d>(point))
                                               {
                                                   return;
                                               }
                                               const double dt = std::abs(point_detail(field, level, point));
                                               if (dt > parameters.epsilon)
                                               {
                                                   index_yz_t yz;
                                                   for (std::size_t dir = 1; dir < d; ++dir)
                                                   {
                                                       yz[dir - 1] = point[dir];
                                                   }
                                                   significant[level][yz].add_point(point[0]);
                                                   if (dt > refine_factor * parameters.epsilon && level < max_lv)
                                                   {
                                                       strong[level][yz].add_point(point[0]);
                                                   }
                                               }
                                           });
        }
        const ca_type significant_ca(significant);
        const ca_type strong_ca(strong);

        ca_type known_points;
        ca_type real_points;
        const auto safety = static_cast<value_t>(parameters.safety_radius);
        for (std::size_t level = max_lv + 1; level-- > min_lv;)
        {
            const auto& domain = mesh.domain(level);
            if (level == min_lv)
            {
                known_points[level] = domain;
            }
            else
            {
                const auto& s = significant_ca[level];
                // children on this level of the strongly significant points of level - 1
                const auto children = intersection(expand(point_projection(strong_ca[level - 1], level), 1), domain);
                const lca_type seeds(union_(expand(s, safety), children), mesh.origin_point(), mesh.scaling_factor());
                const lca_type kept(intersection(union_(seeds, mesh.star_stencil(seeds)), domain), mesh.origin_point(), mesh.scaling_factor());

                if (level == max_lv)
                {
                    known_points[level] = kept;
                }
                else
                {
                    known_points[level] = lca_type(union_(kept, point_projection(known_points[level + 1], level)),
                                                   mesh.origin_point(),
                                                   mesh.scaling_factor());
                }
            }

            if (level < max_lv)
            {
                // the finer level is final: its points need their prediction
                // support here
                const auto& finer         = known_points[level + 1];
                const lca_type finer_real = real_points[level + 1];
                const lca_type finer_predicted(difference(intersection(mesh.star_stencil(finer_real), mesh.domain(level + 1)), finer),
                                               mesh.origin_point(),
                                               mesh.scaling_factor());
                known_points[level] = lca_type(union_(known_points[level],
                                                      mesh.prediction_support(finer, level + 1),
                                                      mesh.prediction_support(finer_predicted, level + 1)),
                                               mesh.origin_point(),
                                               mesh.scaling_factor());
            }

            real_points[level] = level == max_lv
                                   ? known_points[level]
                                   : lca_type(difference(known_points[level], point_projection(known_points[level + 1], level)),
                                              mesh.origin_point(),
                                              mesh.scaling_factor());
        }
        return real_points;
    }

    /**
     * @brief Adapts a point-centred mesh to a field and transfers the field.
     *
     * The new mesh is built from adapted_real_points. The field is then
     * transferred level by level, from the coarsest up: a point that
     * coincides with a coarser one copies it, a point that the old mesh
     * already knew keeps its value, and a new point takes its interpolatory
     * prediction (its detail is zero). Ghosts are updated last.
     */
    template <class Mesh, class Field>
    void adapt(Mesh& mesh, Field& field, const PointAdaptParameters& parameters)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        update_ghosts(field);
        Mesh new_mesh(mesh.box(), mesh.min_level(), mesh.max_level(), adapted_real_points(field, parameters));

        auto new_field            = make_scalar_field<double>(field.name(), new_mesh);
        const auto& old_reference = mesh[mesh_id_t::reference];
        const auto& old_predicted = mesh[mesh_id_t::predicted];
        const auto& new_reference = new_mesh[mesh_id_t::reference];
        const auto storage        = [](const auto& reference, std::size_t level, const auto& point)
        {
            return static_cast<std::size_t>(reference.get_index(level, point));
        };

        for (std::size_t level = new_mesh.min_level(); level <= new_mesh.max_level(); ++level)
        {
            const typename Mesh::lca_type known(new_mesh.known(level), new_mesh.origin_point(), new_mesh.scaling_factor());
            detail::for_each_point<Mesh>(known,
                                         [&](const auto& point)
                                         {
                                             auto& value = new_field.array()[storage(new_reference, level, point)];
                                             if (level > new_mesh.min_level() && !detail::is_odd_point<Mesh::dim>(point))
                                             {
                                                 const point_coords_t<Mesh> coarse = point / 2;
                                                 value = new_field.array()[storage(new_reference, level - 1, coarse)];
                                             }
                                             else if (find(old_reference[level], point) != -1 && find(old_predicted[level], point) == -1)
                                             {
                                                 value = field.array()[storage(old_reference, level, point)];
                                             }
                                             else
                                             {
                                                 value = predicted_value(new_field, level, point);
                                             }
                                         });
        }

        mesh.swap(new_mesh);
        field.resize();
        field.array() = new_field.array();
        update_ghosts(field);
    }

    template <class Mesh, class Field>
    void adapt(Mesh& mesh, Field& field, double epsilon)
    {
        adapt(mesh, field, PointAdaptParameters{epsilon});
    }

} // namespace samurai::fd
