// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "../../algorithm.hpp"
#include "../../box.hpp"
#include "../../cell_array.hpp"
#include "../../concepts.hpp"
#include "../../mesh.hpp"
#include "../../samurai_config.hpp"
#include "../../subset/node.hpp"
#include "../../subset/point_projection.hpp"

namespace samurai::fd
{
    /**
     * @brief Point collections of a point-centred mesh.
     *
     * - `cells`: the real points. Each physical point is real on one level
     *   only, the finest one that holds it. The name is the one fields and
     *   for_each_cell expect.
     * - `injected`: copies of finer known points on coarser levels, filled by
     *   field injection. Together with the real points they form the known
     *   points: every real point is known on its level and on all coarser
     *   levels.
     * - `predicted`: points of the stencil footprint of real points that are
     *   not known, filled by interpolatory prediction from the level below.
     *   Together with the injected points they give every real point all
     *   its stencil neighbours on its own level, across level jumps.
     * - `reference`: known and predicted points, the collection that indexes
     *   field storage.
     */
    enum class PointMeshId
    {
        cells     = 0,
        injected  = 1,
        predicted = 2,
        reference = 3,
        count     = 4
    };

    /**
     * @brief Compile-time parameters of a point-centred mesh.
     *
     * @tparam dim_ space dimension
     * @tparam prediction_stencil_radius_ radius s of the interpolatory
     *         prediction: an odd fine point is interpolated from the 2s
     *         coarse points k-s+1..k+s, so the prediction is exact for
     *         polynomials of degree 2s-1 and the details of a smooth function
     *         are O(h^{2s}).
     * @tparam stencil_radius_ radius of the stencils the schemes read around
     *         a real point, at the point's level
     */
    template <std::size_t dim_, std::size_t prediction_stencil_radius_ = 2, std::size_t stencil_radius_ = 1, class TInterval = default_config::interval_t>
    struct PointMeshConfig
    {
        static constexpr std::size_t dim                       = dim_;
        static constexpr std::size_t prediction_stencil_radius = prediction_stencil_radius_;
        static constexpr std::size_t stencil_radius            = stencil_radius_;
        using interval_t                                       = TInterval;

        /// Number of coarse points of the prediction stencil, 2s: also its order.
        static constexpr std::size_t prediction_order = 2 * prediction_stencil_radius;

        static_assert(prediction_stencil_radius >= 1);
        static_assert(stencil_radius >= 1);
    };

    /**
     * @brief Adaptive point-centred mesh.
     *
     * At level l, index k is the point origin + k * scaling_factor / 2^l
     * (`cell.corner()` gives its coordinates). The domain is closed: a box
     * [a, b] at level l holds the points a, a + h, ..., b, boundary points
     * included.
     *
     * The mesh is built from its real points; the injected, predicted and
     * reference collections follow from them. The constructor checks that the
     * real points form a valid point-centred mesh and throws
     * std::runtime_error otherwise:
     * - real points lie inside the domain;
     * - no point is real on two levels;
     * - every point of the coarsest level is known;
     * - the prediction support of every predicted point and of every real
     *   point above the coarsest level is known on the level below.
     *
     * The prediction support of a point at level l is over-approximated by
     * the box of radius prediction_order - 1 around it (2 * prediction_order
     * - 3 near the boundary, where the stencil is shifted inwards), brought
     * to level l-1 by point set projection. It is exact for the points odd in
     * every direction and wider than needed in the directions where a point
     * is even.
     */
    template <class Config>
    class PointMesh
    {
      public:

        using config_t = Config;

        static constexpr std::size_t dim = config_t::dim;

        using mesh_id_t     = PointMeshId;
        using interval_t    = typename config_t::interval_t;
        using value_t       = typename interval_t::value_t;
        using coord_index_t = typename interval_t::coord_index_t;
        using index_t       = typename interval_t::index_t;

        using ca_type  = CellArray<dim, interval_t>;
        using lca_type = typename ca_type::lca_type;
        using cell_t   = typename ca_type::cell_t;
        using coords_t = typename lca_type::coords_t;

        using mesh_t = MeshIDArray<ca_type, mesh_id_t>;

        /// Uniform mesh: every point of the domain is real on max_level.
        PointMesh(const Box<double, dim>& box, std::size_t min_level, std::size_t max_level);

        /// Mesh whose real points are given level by level.
        PointMesh(const Box<double, dim>& box, std::size_t min_level, std::size_t max_level, const ca_type& real_points);

        std::size_t min_level() const;
        std::size_t max_level() const;

        const ca_type& operator[](mesh_id_t mesh_id) const;

        /// The domain points at a level, boundary points included.
        const lca_type& domain(std::size_t level) const;
        /// Index of the last domain point at a level in a direction (the first one is 0).
        value_t last_index(std::size_t level, std::size_t direction) const;

        std::size_t nb_cells(mesh_id_t mesh_id = mesh_id_t::reference) const;
        std::size_t nb_cells(std::size_t level, mesh_id_t mesh_id = mesh_id_t::reference) const;

        template <typename... T>
        const interval_t& get_interval(std::size_t level, const interval_t& interval, T... index) const;
        template <class E>
        const interval_t& get_interval(std::size_t level, const interval_t& interval, const xt::xexpression<E>& index) const;
        template <class E>
        const interval_t& get_interval(std::size_t level, const xt::xexpression<E>& coord) const;

        template <typename... T>
        index_t get_index(std::size_t level, value_t i, T... index) const;

        const coords_t& origin_point() const;
        double scaling_factor() const;
        double cell_length(std::size_t level) const;

        void swap(PointMesh& other) noexcept;

        const Box<double, dim>& box() const;

        /// The known points of a level: real or injected.
        auto known(std::size_t level) const;

        /// The points a scheme may read around each point of `set`, at the
        /// same level: the box of radius stencil_radius, which holds any
        /// stencil of that radius.
        template <class Set>
        auto stencil_footprint(const Set& set) const;

        /// The points of level - 1 that the prediction of the points of `set`
        /// (at `level`) reads, over-approximated (see the class documentation).
        template <class Set>
        auto prediction_support(const Set& set, std::size_t level) const;

      private:

        void build_domain();
        void update_sub_mesh();
        void check_consistency() const;

        std::size_t m_min_level;
        std::size_t m_max_level;
        Box<double, dim> m_box;
        coords_t m_origin_point;
        coords_t m_box_length;
        double m_scaling_factor;
        ca_type m_domain;
        mesh_t m_points;
    };

    template <class Config>
    PointMesh<Config>::PointMesh(const Box<double, dim>& box, std::size_t min_level, std::size_t max_level)
        : m_min_level(min_level)
        , m_max_level(max_level)
        , m_box(box)
        , m_origin_point(box.min_corner())
        , m_box_length(box.length())
        , m_scaling_factor(1.)
    {
        build_domain();
        ca_type real_points;
        real_points[max_level]     = m_domain[max_level];
        m_points[mesh_id_t::cells] = real_points;
        update_sub_mesh();
    }

    template <class Config>
    PointMesh<Config>::PointMesh(const Box<double, dim>& box, std::size_t min_level, std::size_t max_level, const ca_type& real_points)
        : m_min_level(min_level)
        , m_max_level(max_level)
        , m_box(box)
        , m_origin_point(box.min_corner())
        , m_box_length(box.length())
        , m_scaling_factor(1.)
    {
        build_domain();
        m_points[mesh_id_t::cells] = real_points;
        update_sub_mesh();
    }

    template <class Config>
    void PointMesh<Config>::build_domain()
    {
        if (m_min_level > m_max_level || m_max_level > ca_type::max_size)
        {
            throw std::runtime_error(fmt::format("PointMesh: invalid level range [{}, {}]", m_min_level, m_max_level));
        }
        for (std::size_t level = m_min_level; level <= m_max_level; ++level)
        {
            // A closed box [a, b] holds the points a .. b. The cell-centred
            // constructor discretises [a, b) into cells, so enlarging the box
            // by one step gives exactly one more index per direction.
            const double h = cell_length(level);
            auto enlarged  = m_box;
            enlarged.max_corner() += h;
            m_domain[level] = lca_type(level, enlarged, m_origin_point, lca_type::default_approx_box_tol, m_scaling_factor);
        }

        // The prediction of level min_level + 1 interpolates through
        // prediction_order points of the coarsest level in each direction.
        const double h_min = cell_length(m_min_level);
        for (std::size_t d = 0; d < dim; ++d)
        {
            const auto n_points = static_cast<std::size_t>(std::lround(m_box_length[d] / h_min)) + 1;
            if (n_points < config_t::prediction_order)
            {
                throw std::runtime_error(
                    fmt::format("PointMesh: the coarsest level has fewer points than the prediction order ({} < {}) in direction {}",
                                n_points,
                                config_t::prediction_order,
                                d));
            }
        }
    }

    template <class Config>
    template <class Set>
    auto PointMesh<Config>::stencil_footprint(const Set& set) const
    {
        return expand(set, static_cast<value_t>(config_t::stencil_radius));
    }

    template <class Config>
    template <class Set>
    auto PointMesh<Config>::prediction_support(const Set& set, std::size_t level) const
    {
        // Away from the boundary, the coarse points k-s+1..k+s that predict
        // the fine point 2k+1 lie within prediction_order - 1 fine points.
        constexpr auto order   = static_cast<value_t>(config_t::prediction_order);
        constexpr auto centred = order - 1;
        // Closer than that to the boundary, the stencil is shifted inwards and
        // reaches up to 2 * prediction_order - 3 fine points.
        constexpr auto shifted = 2 * order - 3;

        const auto boundary_band = difference(m_domain[level], contract(m_domain[level], static_cast<std::size_t>(centred)));
        return intersection(union_(point_projection(expand(set, centred), level - 1),
                                   point_projection(expand(intersection(set, boundary_band), shifted), level - 1)),
                            m_domain[level - 1]);
    }

    template <class Config>
    void PointMesh<Config>::update_sub_mesh()
    {
        const auto& real = m_points[mesh_id_t::cells];

        ca_type known_points;
        ca_type injected;
        for (std::size_t level = m_max_level + 1; level-- > m_min_level;)
        {
            if (level == m_max_level)
            {
                known_points[level] = real[level];
            }
            else
            {
                known_points[level] = lca_type(union_(real[level], point_projection(known_points[level + 1], level)),
                                               m_origin_point,
                                               m_scaling_factor);
                injected[level]     = lca_type(difference(known_points[level], real[level]), m_origin_point, m_scaling_factor);
            }
        }

        ca_type predicted;
        ca_type reference;
        for (std::size_t level = m_min_level; level <= m_max_level; ++level)
        {
            predicted[level] = lca_type(difference(intersection(stencil_footprint(real[level]), m_domain[level]), known_points[level]),
                                        m_origin_point,
                                        m_scaling_factor);
            reference[level] = lca_type(union_(known_points[level], predicted[level]), m_origin_point, m_scaling_factor);
        }

        m_points[mesh_id_t::injected]  = injected;
        m_points[mesh_id_t::predicted] = predicted;
        reference.update_index();
        m_points[mesh_id_t::reference] = reference;

        // every collection addresses field storage through the reference
        for (auto id : {mesh_id_t::cells, mesh_id_t::injected, mesh_id_t::predicted})
        {
            for_each_interval(m_points[id],
                              [&](std::size_t level, auto& interval, const auto& index)
                              {
                                  interval.index = m_points[mesh_id_t::reference][level].get_interval(interval, index).index;
                              });
        }

        check_consistency();
    }

    template <class Config>
    void PointMesh<Config>::check_consistency() const
    {
        const auto& real      = m_points[mesh_id_t::cells];
        const auto& predicted = m_points[mesh_id_t::predicted];

        const auto fail = [](std::string_view what, std::size_t level)
        {
            throw std::runtime_error(fmt::format("PointMesh: {} at level {}", what, level));
        };

        for (std::size_t level = 0; level <= ca_type::max_size; ++level)
        {
            if ((level < m_min_level || level > m_max_level) && !real[level].empty())
            {
                fail("real points outside the level range", level);
            }
        }

        for (std::size_t level = m_min_level; level <= m_max_level; ++level)
        {
            if (!difference(real[level], m_domain[level]).empty())
            {
                fail("real points outside the domain", level);
            }
            if (level < m_max_level && !intersection(real[level], point_projection(known(level + 1), level)).empty())
            {
                fail("points real on two levels", level);
            }
            if (level > m_min_level)
            {
                if (!difference(prediction_support(predicted[level], level), known(level - 1)).empty())
                {
                    fail("predicted points whose prediction support is not known", level);
                }
                // every known point carries a detail at its own level, which
                // needs its prediction support
                if (!difference(prediction_support(known(level), level), known(level - 1)).empty())
                {
                    fail("known points whose prediction support is not known", level);
                }
            }
        }

        if (!difference(m_domain[m_min_level], known(m_min_level)).empty())
        {
            fail("domain points that are not known", m_min_level);
        }
    }

    template <class Config>
    std::size_t PointMesh<Config>::min_level() const
    {
        return m_min_level;
    }

    template <class Config>
    std::size_t PointMesh<Config>::max_level() const
    {
        return m_max_level;
    }

    template <class Config>
    auto PointMesh<Config>::operator[](mesh_id_t mesh_id) const -> const ca_type&
    {
        return m_points[mesh_id];
    }

    template <class Config>
    auto PointMesh<Config>::domain(std::size_t level) const -> const lca_type&
    {
        return m_domain[level];
    }

    template <class Config>
    auto PointMesh<Config>::box() const -> const Box<double, dim>&
    {
        return m_box;
    }

    template <class Config>
    auto PointMesh<Config>::known(std::size_t level) const
    {
        return difference(m_points[mesh_id_t::reference][level], m_points[mesh_id_t::predicted][level]);
    }

    template <class Config>
    auto PointMesh<Config>::last_index(std::size_t level, std::size_t direction) const -> value_t
    {
        return static_cast<value_t>(std::lround(m_box_length[direction] / cell_length(level)));
    }

    template <class Config>
    std::size_t PointMesh<Config>::nb_cells(mesh_id_t mesh_id) const
    {
        return m_points[mesh_id].nb_cells();
    }

    template <class Config>
    std::size_t PointMesh<Config>::nb_cells(std::size_t level, mesh_id_t mesh_id) const
    {
        return m_points[mesh_id][level].nb_cells();
    }

    template <class Config>
    template <typename... T>
    auto PointMesh<Config>::get_interval(std::size_t level, const interval_t& interval, T... index) const -> const interval_t&
    {
        return m_points[mesh_id_t::reference].get_interval(level, interval, index...);
    }

    template <class Config>
    template <class E>
    auto
    PointMesh<Config>::get_interval(std::size_t level, const interval_t& interval, const xt::xexpression<E>& index) const -> const interval_t&
    {
        return m_points[mesh_id_t::reference].get_interval(level, interval, index);
    }

    template <class Config>
    template <class E>
    auto PointMesh<Config>::get_interval(std::size_t level, const xt::xexpression<E>& coord) const -> const interval_t&
    {
        return m_points[mesh_id_t::reference].get_interval(level, coord);
    }

    template <class Config>
    template <typename... T>
    auto PointMesh<Config>::get_index(std::size_t level, value_t i, T... index) const -> index_t
    {
        return m_points[mesh_id_t::reference].get_index(level, i, index...);
    }

    template <class Config>
    auto PointMesh<Config>::origin_point() const -> const coords_t&
    {
        return m_origin_point;
    }

    template <class Config>
    double PointMesh<Config>::scaling_factor() const
    {
        return m_scaling_factor;
    }

    template <class Config>
    double PointMesh<Config>::cell_length(std::size_t level) const
    {
        return samurai::cell_length(m_scaling_factor, level);
    }

    template <class Config>
    void PointMesh<Config>::swap(PointMesh& other) noexcept
    {
        using std::swap;
        swap(m_min_level, other.m_min_level);
        swap(m_max_level, other.m_max_level);
        swap(m_origin_point, other.m_origin_point);
        swap(m_box_length, other.m_box_length);
        swap(m_scaling_factor, other.m_scaling_factor);
        swap(m_domain, other.m_domain);
        swap(m_points, other.m_points);
    }

} // namespace samurai::fd

namespace samurai
{
    template <class Config>
    struct is_mesh_impl<fd::PointMesh<Config>> : std::true_type
    {
    };
} // namespace samurai
