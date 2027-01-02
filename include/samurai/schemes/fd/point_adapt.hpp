// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <tuple>

#include "../../algorithm.hpp"
#include "../../arguments.hpp"
#include "../../cell_list.hpp"
#include "../../mr/config.hpp"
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
     *   (Harten's predictive refinement). The factor 2^(2s+1) that the decay
     *   of the details of a well-resolved function suggests refines too late
     *   on steep features: the scheme then creates details above epsilon
     *   where the fine points are missing. make_MRAdapt sets it to
     *   2^regularity, 2 by default.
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
     * With several fields, a point is significant when the detail of one of
     * them is; each field compares its detail with its own threshold
     * (`epsilons`, one per field, in the order of the fields). The fields
     * must have their ghosts up to date.
     */
    template <class Field, class... Fields>
    auto adapted_real_points(const PointAdaptParameters& parameters,
                             const std::array<double, 1 + sizeof...(Fields)>& epsilons,
                             const Field& field,
                             const Fields&... fields)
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
                                               // detail relative to the threshold of its field
                                               const std::array<double, 1 + sizeof...(fields)> details{
                                                   std::abs(point_detail(field, level, point)),
                                                   std::abs(point_detail(fields, level, point))...};
                                               double dt = 0.;
                                               for (std::size_t k = 0; k < details.size(); ++k)
                                               {
                                                   dt = std::max(dt, details[k] / epsilons[k]);
                                               }
                                               if (dt > 1.)
                                               {
                                                   index_yz_t yz;
                                                   for (std::size_t dir = 1; dir < d; ++dir)
                                                   {
                                                       yz[dir - 1] = point[dir];
                                                   }
                                                   significant[level][yz].add_point(point[0]);
                                                   if (dt > refine_factor && level < max_lv)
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
                const lca_type kept(intersection(union_(seeds, mesh.stencil_footprint(seeds)), domain),
                                    mesh.origin_point(),
                                    mesh.scaling_factor());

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
                const lca_type finer_predicted(difference(intersection(mesh.stencil_footprint(finer_real), mesh.domain(level + 1)), finer),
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
     * @brief Adapts a point-centred mesh to its fields and transfers them.
     *
     * The new mesh is built from adapted_real_points. Each field is then
     * transferred level by level, from the coarsest up: a point that
     * coincides with a coarser one copies it, a point that the old mesh
     * already knew keeps its value, and a new point takes its interpolatory
     * prediction (its detail is zero). Ghosts are updated last. Every field
     * must live on `mesh`.
     */
    template <class Mesh, class... Fields>
    void adapt(Mesh& mesh, const PointAdaptParameters& parameters, const std::array<double, sizeof...(Fields)>& epsilons, Fields&... fields)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        (update_ghosts(fields), ...);
        Mesh new_mesh(mesh.box(), mesh.min_level(), mesh.max_level(), adapted_real_points(parameters, epsilons, fields...));

        auto new_values           = std::make_tuple(make_scalar_field<double>(fields.name(), new_mesh)...);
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
                                             const std::size_t index = storage(new_reference, level, point);
                                             if (level > new_mesh.min_level() && !detail::is_odd_point<Mesh::dim>(point))
                                             {
                                                 const point_coords_t<Mesh> coarse = point / 2;
                                                 const std::size_t coarse_index    = storage(new_reference, level - 1, coarse);
                                                 std::apply(
                                                     [&](auto&... values)
                                                     {
                                                         ((values.array()[index] = values.array()[coarse_index]), ...);
                                                     },
                                                     new_values);
                                             }
                                             else if (find(old_reference[level], point) != -1 && find(old_predicted[level], point) == -1)
                                             {
                                                 const std::size_t old_index = storage(old_reference, level, point);
                                                 std::apply(
                                                     [&](auto&... values)
                                                     {
                                                         ((values.array()[index] = fields.array()[old_index]), ...);
                                                     },
                                                     new_values);
                                             }
                                             else
                                             {
                                                 std::apply(
                                                     [&](auto&... values)
                                                     {
                                                         ((values.array()[index] = predicted_value(values, level, point)), ...);
                                                     },
                                                     new_values);
                                             }
                                         });
        }

        mesh.swap(new_mesh);
        std::apply(
            [&](auto&... values)
            {
                ((fields.resize(), fields.array() = values.array()), ...);
            },
            new_values);
        (update_ghosts(fields), ...);
    }

    template <class Mesh, class Field>
    void adapt(Mesh& mesh, Field& field, const PointAdaptParameters& parameters)
    {
        fd::adapt(mesh, parameters, {parameters.epsilon}, field);
    }

    template <class Mesh, class Field>
    void adapt(Mesh& mesh, Field& field, double epsilon)
    {
        fd::adapt(mesh, field, PointAdaptParameters{epsilon});
    }

    /**
     * @brief Multiresolution adaptation of point-centred fields, driven by a
     * samurai::mra_config like the finite-volume make_MRAdapt.
     *
     * - `epsilon`: threshold on the details (relative to max |u| of each field
     *   with `relative_detail`);
     * - `regularity`: sets the predictive refinement, which keeps the children
     *   of a point whose detail exceeds 2^regularity * epsilon.
     * The command-line options --mr-eps, --mr-regularity and --mr-rel-detail
     * apply, as for finite volumes. All the fields must share one mesh.
     */
    template <class Field, class... Fields>
    class PointMRAdapt
    {
      public:

        explicit PointMRAdapt(Field& field, Fields&... fields)
            : m_fields(field, fields...)
        {
        }

        void operator()(mra_config& config)
        {
            config.parse_args();
            std::apply(
                [&](auto&... fields)
                {
                    const PointAdaptParameters parameters{config.epsilon(), 1, std::exp2(config.regularity())};
                    std::array<double, sizeof...(fields)> epsilons;
                    std::size_t k = 0;
                    ((epsilons[k++] = config.relative_detail() ? config.epsilon() * max_abs_real(fields) : config.epsilon()), ...);
                    fd::adapt(std::get<0>(m_fields).get().mesh(), parameters, epsilons, fields.get()...);
                },
                m_fields);
        }

      private:

        template <class F>
        static double max_abs_real(const std::reference_wrapper<F>& field)
        {
            double value = 0;
            for_each_cell(field.get().mesh()[F::mesh_t::mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              value = std::max(value, std::abs(field.get()[cell]));
                          });
            // a zero field has no detail: keep the absolute threshold
            return value > 0 ? value : 1.;
        }

        std::tuple<std::reference_wrapper<Field>, std::reference_wrapper<Fields>...> m_fields;
    };

    template <class Field, class... Fields>
    auto make_MRAdapt(Field& field, Fields&... fields)
    {
        return PointMRAdapt<Field, Fields...>(field, fields...);
    }

} // namespace samurai::fd
