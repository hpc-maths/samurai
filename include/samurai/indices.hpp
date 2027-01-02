// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "algorithm.hpp"
#include <tuple>

namespace samurai
{
    namespace detail
    {
        /**
         * Mesh id and level range where the projection/prediction ghosts of the PETSc assembly are looked for.
         * With MPI, the flux loops of the assembly also use ghosts that are only in the reference mesh (ghosts needed to compute
         * the fluxes at the interfaces with a neighbour subdomain, possibly one level below/above the local levels).
         * They must get their projection/prediction equation too, otherwise they become empty rows.
         */
        template <class Mesh>
        SAMURAI_INLINE auto proj_pred_ghost_search(const Mesh& mesh)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
#ifdef SAMURAI_WITH_MPI
            return std::make_tuple(mesh_id_t::reference, mesh[mesh_id_t::reference].min_level(), mesh[mesh_id_t::reference].max_level());
#else
            return std::make_tuple(mesh_id_t::cells_and_ghosts, mesh[mesh_id_t::cells].min_level(), mesh[mesh_id_t::cells].max_level());
#endif
        }
    }

    template <class Mesh>
    SAMURAI_INLINE auto get_index_start(const Mesh& mesh, const typename Mesh::mesh_interval_t& mesh_interval)
    {
        static constexpr std::size_t dim = Mesh::dim;
        using value_t                    = typename Mesh::value_t;

        xt::xtensor_fixed<value_t, xt::xshape<dim>> coord;
        coord[0] = mesh_interval.i.start;
        for (std::size_t d = 1; d < dim; ++d)
        {
            coord[d] = mesh_interval.index[d - 1];
        }
        return mesh.get_index(mesh_interval.level, coord);
    }

    template <class Mesh, class Vector>
    SAMURAI_INLINE auto
    get_index_start_translated(const Mesh& mesh, const typename Mesh::mesh_interval_t& mesh_interval, const Vector& translation_vect)
    {
        static constexpr std::size_t dim = Mesh::dim;
        using value_t                    = typename Mesh::value_t;

        xt::xtensor_fixed<value_t, xt::xshape<dim>> coord;
        coord[0] = mesh_interval.i.start + translation_vect[0];
        for (std::size_t d = 1; d < dim; ++d)
        {
            coord[d] = mesh_interval.index[d - 1] + translation_vect[d];
        }
        return mesh.get_index(mesh_interval.level, coord);
    }

    template <class Mesh, class Vector>
    SAMURAI_INLINE auto
    get_index_start_children(const Mesh& mesh, typename Mesh::mesh_interval_t& mesh_interval, const Vector& translation_vect)
    {
        static constexpr std::size_t dim = Mesh::dim;
        using value_t                    = typename Mesh::value_t;

        xt::xtensor_fixed<value_t, xt::xshape<dim>> coord;
        coord[0] = 2 * mesh_interval.i.start + translation_vect[0];
        for (std::size_t d = 1; d < dim; ++d)
        {
            coord[d] = 2 * mesh_interval.index[d - 1] + translation_vect[d];
        }
        return mesh.get_index(mesh_interval.level + 1, coord);
    }

    /**
     * Used to define the projection operator.
     */
    template <typename DesiredIndexType, class Mesh, class Func>
    SAMURAI_INLINE void for_each_projection_ghost_and_children_cells(const Mesh& mesh, Func&& f)
    {
        using mesh_id_t                                 = typename Mesh::mesh_id_t;
        using mesh_interval_t                           = typename Mesh::mesh_interval_t;
        static constexpr std::size_t dim                = Mesh::dim;
        static constexpr std::size_t number_of_children = (1 << dim);

        static_assert(dim >= 1 && dim <= 3,
                      "for_each_projection_ghost_and_children_cells() not "
                      "implemented for this dimension");

        auto [ghost_mesh_id, min_level, max_level] = detail::proj_pred_ghost_search(mesh);

        for (std::size_t level = min_level; level < max_level; ++level)
        {
            auto projection_ghosts = intersection(mesh[ghost_mesh_id][level], mesh[mesh_id_t::cells][level + 1]).on(level);
            for_each_meshinterval<mesh_interval_t>(
                projection_ghosts,
                [&](auto mesh_interval)
                {
                    auto& i = mesh_interval.i;

                    auto cell_start = static_cast<DesiredIndexType>(get_index_start(mesh, mesh_interval));
                    std::array<DesiredIndexType, number_of_children> children;
                    if constexpr (dim == 1)
                    {
                        std::array<int, dim> translation_0{0};
                        auto child_start = static_cast<DesiredIndexType>(get_index_start_children(mesh, mesh_interval, translation_0));
                        for (DesiredIndexType ii = 0; ii < static_cast<DesiredIndexType>(i.size()); ++ii)
                        {
                            auto cell   = cell_start + ii;
                            children[0] = child_start + 2 * ii;     // left:  (2i  )
                            children[1] = child_start + 2 * ii + 1; // right: (2i+1)
                            f(level, cell, children);
                        }
                    }
                    else if constexpr (dim == 2)
                    {
                        std::array<int, dim> j{0, 0};
                        auto children_row_2j_start = static_cast<DesiredIndexType>(get_index_start_children(mesh, mesh_interval, j));
                        std::array<int, dim> jp1{0, 1};
                        auto children_row_2jp1_start = static_cast<DesiredIndexType>(get_index_start_children(mesh, mesh_interval, jp1));
                        for (DesiredIndexType ii = 0; ii < static_cast<DesiredIndexType>(i.size()); ++ii)
                        {
                            auto cell   = cell_start + ii;
                            children[0] = children_row_2j_start + 2 * ii;       // bottom-left:  (2i  , 2j  )
                            children[1] = children_row_2j_start + 2 * ii + 1;   // bottom-right: (2i+1, 2j  )
                            children[2] = children_row_2jp1_start + 2 * ii;     // top-left:     (2i  , 2j+1)
                            children[3] = children_row_2jp1_start + 2 * ii + 1; // top-right:    (2i+1, 2j+1)
                            f(level, cell, children);
                        }
                    }
                    else if constexpr (dim == 3)
                    {
                        std::array<int, dim> j_k{0, 0, 0};
                        auto children_2j_2k_start = static_cast<DesiredIndexType>(get_index_start_children(mesh, mesh_interval, j_k));
                        std::array<int, dim> jp1_k{0, 1, 0};
                        auto children_2jp1_2k_start = static_cast<DesiredIndexType>(get_index_start_children(mesh, mesh_interval, jp1_k));
                        std::array<int, dim> j_kp1{0, 0, 1};
                        auto children_2j_2kp1_start = static_cast<DesiredIndexType>(get_index_start_children(mesh, mesh_interval, j_kp1));
                        std::array<int, dim> jp1_kp1{0, 1, 1};
                        auto children_2jp1_2kp1_start = static_cast<DesiredIndexType>(get_index_start_children(mesh, mesh_interval, jp1_kp1));
                        for (DesiredIndexType ii = 0; ii < static_cast<DesiredIndexType>(i.size()); ++ii)
                        {
                            auto cell   = cell_start + ii;
                            children[0] = children_2j_2k_start + 2 * ii;         // (2i  , 2j  , 2k  )
                            children[1] = children_2j_2k_start + 2 * ii + 1;     // (2i+1, 2j  , 2k  )
                            children[2] = children_2jp1_2k_start + 2 * ii;       // (2i  , 2j+1, 2k  )
                            children[3] = children_2jp1_2k_start + 2 * ii + 1;   // (2i+1, 2j+1, 2k  )
                            children[4] = children_2jp1_2kp1_start + 2 * ii;     // (2i  , 2j+1, 2k+1)
                            children[5] = children_2jp1_2kp1_start + 2 * ii + 1; // (2i+1, 2j+1, 2k+1)
                            children[6] = children_2j_2kp1_start + 2 * ii;       // (2i  , 2j  , 2k+1)
                            children[7] = children_2j_2kp1_start + 2 * ii + 1;   // (2i+1, 2j  , 2k+1)
                            f(level, cell, children);
                        }
                    }
                });
        }
    }

    /**
     * Used for the allocation of the matrix rows where the projection operator
     * is used.
     */
    template <class Mesh, class Func>
    SAMURAI_INLINE void for_each_projection_ghost(const Mesh& mesh, Func&& f)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        auto [ghost_mesh_id, min_level, max_level] = detail::proj_pred_ghost_search(mesh);

        for (std::size_t level = min_level; level < max_level; ++level)
        {
            auto set = intersection(mesh[ghost_mesh_id][level], mesh[mesh_id_t::cells][level + 1]).on(level);

            for_each_cell(mesh, set, std::forward<Func>(f));
        }
    }

    /**
     * Used for the allocation of the matrix rows where the prediction operator
     * is used.
     */
    template <class Mesh, class Func>
    SAMURAI_INLINE void for_each_prediction_ghost(const Mesh& mesh, Func&& f)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        auto [ghost_mesh_id, min_level, max_level] = detail::proj_pred_ghost_search(mesh);

        for (std::size_t level = min_level + 1; level <= max_level; ++level)
        {
            auto set = intersection(mesh[ghost_mesh_id][level], mesh[mesh_id_t::cells][level - 1]).on(level);

            for_each_cell(mesh, set, std::forward<Func>(f));
        }
    }

    template <class Mesh, class Func>
    SAMURAI_INLINE void for_each_outside_ghost(const Mesh& mesh, Func&& f)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        auto min_level = mesh[mesh_id_t::reference].min_level();
        auto max_level = mesh[mesh_id_t::reference].max_level();

        for (std::size_t level = min_level; level <= max_level; ++level)
        {
            auto set = difference(mesh[mesh_id_t::reference][level], mesh.domain(level)).on(level);

            for_each_cell(mesh, set, std::forward<Func>(f));
        }
    }
}
