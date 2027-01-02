// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <fmt/format.h>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

#include "../algorithm.hpp"
#include "../algorithm/graduation.hpp" // unused here, kept for user code that gets make_graduation from this header
#include "../box.hpp"
#include "../ghost_construction.hpp"
#include "../mesh.hpp"
#include "../samurai_config.hpp"
#include "../stencil.hpp"
#include "../subset/apply.hpp"
#include "../subset/node.hpp"
#include "../timers.hpp"

using namespace xt::placeholders;

namespace samurai
{
    enum class MRMeshId
    {
        cells            = 0,
        cells_and_ghosts = 1,
        proj_cells       = 2,
        union_cells      = 3,
        reference        = 4,
        count            = 5,
        all_cells        = reference
    };

    template <class Config>
    class MRMesh;

    template <class Config>
    struct get_mesh_id<MRMesh<Config>>
    {
        using type = MRMeshId;
    };

    template <std::size_t dim_,
              std::size_t max_stencil_width_    = default_config::ghost_width,
              std::size_t graduation_width_     = default_config::graduation_width,
              std::size_t prediction_order_     = default_config::prediction_stencil_radius,
              std::size_t max_refinement_level_ = default_config::max_level,
              class TInterval                   = default_config::interval_t>
    struct [[deprecated("Use samurai::mesh_config instead")]] MRConfig
    {
        // cppcheck-suppress-begin unusedStructMember

        static constexpr std::size_t dim                  = dim_;
        static constexpr std::size_t max_refinement_level = max_refinement_level_;

        // deprecated interface
        [[deprecated("Use max_stencil_radius() method instead")]] static constexpr int max_stencil_width      = max_stencil_width_;
        [[deprecated("Use prediction_stencil_radius instead")]] static constexpr int prediction_order         = prediction_order_;
        [[deprecated("Use graduation_width() method instead")]] static constexpr std::size_t graduation_width = graduation_width_;
        [[deprecated("Use ghost_width() method instead")]] static constexpr int ghost_width = std::max(static_cast<int>(max_stencil_width_),
                                                                                                       static_cast<int>(prediction_order_));

        // new interface
        static constexpr int prediction_stencil_radius = prediction_order_;

        // cppcheck-suppress-end unusedStructMember

        using interval_t = TInterval;
        using mesh_id_t  = MRMeshId;
    };

    template <class Config>
    class MRMesh : public samurai::Mesh_base<MRMesh<Config>, Config>
    {
      public:

        using base_type       = samurai::Mesh_base<MRMesh<Config>, Config>;
        using self_type       = MRMesh<Config>;
        using mpi_subdomain_t = typename base_type::mpi_subdomain_t;
        using config_t        = Config;

        static constexpr std::size_t dim = config_t::dim;

        using mesh_id_t  = typename base_type::mesh_id_t;
        using interval_t = typename base_type::interval_t;
        using cl_type    = typename base_type::cl_type;
        using lcl_type   = typename base_type::lcl_type;

        using ca_type  = typename base_type::ca_type;
        using lca_type = typename base_type::lca_type;

        using base_type::ghost_width;
        using base_type::max_stencil_radius;

        MRMesh() = default;
        explicit MRMesh(const config_t& config);
        MRMesh(const ca_type& ca, const self_type& ref_mesh);
        MRMesh(const cl_type& cl, const self_type& ref_mesh);
        MRMesh(const cl_type& cl, const config_t& config);
        MRMesh(const ca_type& ca, const config_t& config);
        MRMesh(const samurai::Box<double, dim>& b, const config_t& config);
        MRMesh(const samurai::DomainBuilder<dim>& domain_builder, const config_t& config);

        // deprecated constructors
        MRMesh(const samurai::Box<double, dim>& b,
               std::size_t min_level,
               std::size_t max_level,
               double approx_box_tol = lca_type::default_approx_box_tol,
               double scaling_factor = 0);
        MRMesh(const samurai::DomainBuilder<dim>& domain_builder,
               std::size_t min_level,
               std::size_t max_level,
               double approx_box_tol = lca_type::default_approx_box_tol,
               double scaling_factor = 0);
        MRMesh(const samurai::Box<double, dim>& b,
               std::size_t min_level,
               std::size_t max_level,
               const std::array<bool, dim>& periodic,
               double approx_box_tol = lca_type::default_approx_box_tol,
               double scaling_factor = 0);

        void update_sub_mesh_impl();
    };

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const config_t& config)
        : base_type(config)
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const ca_type& ca, const self_type& ref_mesh)
        : base_type(ca, ref_mesh)
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const cl_type& cl, const self_type& ref_mesh)
        : base_type(cl, ref_mesh)
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const cl_type& cl, const config_t& config)
        : base_type(cl, config)
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const ca_type& ca, const config_t& config)
        : base_type(ca, config)
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const samurai::Box<double, dim>& b, const config_t& config)
        : base_type(b, config)
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const samurai::DomainBuilder<dim>& domain_builder, const config_t& config)
        : base_type(domain_builder, config)
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const samurai::Box<double, dim>& b,
                                          std::size_t min_level,
                                          std::size_t max_level,
                                          double approx_box_tol,
                                          double scaling_factor_)
        : base_type(b,
                    mesh_config<config_t::dim, config_t::prediction_order, config_t::max_refinement_level, typename config_t::interval_t>()
                        .max_stencil_radius(config_t::max_stencil_width)
                        .graduation_width(config_t::graduation_width)
                        .start_level(max_level)
                        .min_level(min_level)
                        .max_level(max_level)
                        .approx_box_tol(approx_box_tol)
                        .scaling_factor(scaling_factor_))
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const samurai::DomainBuilder<dim>& domain_builder,
                                          std::size_t min_level,
                                          std::size_t max_level,
                                          double approx_box_tol,
                                          double scaling_factor_)
        : base_type(domain_builder,
                    mesh_config<config_t::dim, config_t::prediction_order, config_t::max_refinement_level, typename config_t::interval_t>()
                        .max_stencil_radius(config_t::max_stencil_width)
                        .graduation_width(config_t::graduation_width)
                        .start_level(max_level)
                        .min_level(min_level)
                        .max_level(max_level)
                        .approx_box_tol(approx_box_tol)
                        .scaling_factor(scaling_factor_))
    {
    }

    template <class Config>
    SAMURAI_INLINE MRMesh<Config>::MRMesh(const samurai::Box<double, dim>& b,
                                          std::size_t min_level,
                                          std::size_t max_level,
                                          const std::array<bool, dim>& periodic,
                                          double approx_box_tol,
                                          double scaling_factor_)
        : base_type(b,
                    mesh_config<config_t::dim, config_t::prediction_order, config_t::max_refinement_level, typename config_t::interval_t>()
                        .max_stencil_radius(config_t::max_stencil_width)
                        .graduation_width(config_t::graduation_width)
                        .start_level(max_level)
                        .min_level(min_level)
                        .max_level(max_level)
                        .periodic(periodic)
                        .approx_box_tol(approx_box_tol)
                        .scaling_factor(scaling_factor_))
    {
    }

    namespace detail
    {
        // Adds the prediction ghosts that cells of `level` need to compute their details: those of their
        // parents at level - 1 and of their grandparents at level - 2. `cells_and_ghosts_below(l)` and
        // `cells_below(l)` give the set expressions to add at these two levels. They are called only for
        // the levels that exist: a cell at level 0 has no coarser level, so it adds nothing.
        template <class CellList, class CellsBelow, class CellsAndGhostsBelow>
        void add_ghosts_below(CellList& cell_list,
                              std::size_t level,
                              const CellsBelow& cells_below,
                              const CellsAndGhostsBelow& cells_and_ghosts_below)
        {
            if (level >= 1)
            {
                add_intervals_to(cell_list[level - 1], cells_and_ghosts_below(level - 1));
            }
            if (level >= 2)
            {
                add_intervals_to(cell_list[level - 2], cells_below(level - 2));
            }
        }

        template <class Mesh, class CellList>
        void add_own_prediction_ghosts(const Mesh& mesh, CellList& cell_list)
        {
            using mesh_id_t            = typename Mesh::mesh_id_t;
            constexpr auto pred_radius = Mesh::config_t::prediction_stencil_radius;

            for_each_level(mesh[mesh_id_t::cells],
                           [&](std::size_t level)
                           {
                               add_ghosts_below(
                                   cell_list,
                                   level,
                                   [&](std::size_t coarse_level)
                                   {
                                       return nestedExpand(self(mesh[mesh_id_t::cells][level]).on(coarse_level), pred_radius);
                                   },
                                   [&](std::size_t coarse_level)
                                   {
                                       return intersection(
                                           nestedExpand(self(mesh[mesh_id_t::cells_and_ghosts][level]).on(coarse_level), pred_radius),
                                           nestedExpand(mesh.subdomain(coarse_level), pred_radius));
                                   });
                           });
        }

        template <class Mesh, class CellList, class Filter>
        void add_neighbour_prediction_ghosts(const Mesh& mesh, CellList& cell_list, const Filter& filter)
        {
            using mesh_id_t            = typename Mesh::mesh_id_t;
            constexpr auto pred_radius = Mesh::config_t::prediction_stencil_radius;

            for_each_reaching_neighbour(
                mesh,
                filter,
                [&](std::size_t level, const auto& source)
                {
                    add_ghosts_below(
                        cell_list,
                        level,
                        [&](std::size_t coarse_level)
                        {
                            return intersection(nestedExpand(self(source[mesh_id_t::cells][level]).on(coarse_level), pred_radius),
                                                mesh.subdomain(coarse_level));
                        },
                        [&](std::size_t coarse_level)
                        {
                            // Outside the domain, the ghosts within the prediction radius of the
                            // subdomain, as for the own part: such a ghost lies in no subdomain, and a
                            // rank whose cells are farther away does not keep it (see the own part).
                            return intersection(
                                nestedExpand(self(source[mesh_id_t::cells_and_ghosts][level]).on(coarse_level), pred_radius),
                                union_(mesh.subdomain(coarse_level),
                                       difference(nestedExpand(mesh.subdomain(coarse_level), pred_radius), mesh.domain(coarse_level))));
                        });
                });
        }

        template <class Mesh, class CellList, class Filter>
        void add_periodic_prediction_ghosts(const Mesh& mesh,
                                            CellList& cell_list,
                                            const Filter& filter,
                                            const std::vector<DirectionVector<Mesh::dim>>& directions)
        {
            using mesh_id_t            = typename Mesh::mesh_id_t;
            constexpr auto pred_radius = Mesh::config_t::prediction_stencil_radius;

            for_each_reaching_periodic_image(
                mesh,
                filter,
                directions,
                [&](std::size_t level, const auto& source, const auto& shift)
                {
                    // The ghosts of the image of `cells` that lie in the subdomain, or outside
                    // the domain within the prediction radius of the subdomain along the axes
                    // the image is not shifted along. The latter carry a value to the ghosts
                    // beyond a corner: the periodic directions are copied one after the other,
                    // and a ghost beyond a periodic face and another face is the image, by a
                    // shift across the periodic face, of a ghost beyond the other face only.
                    // Along the shifted axes a ghost outside the domain carries nothing, and
                    // it would come from cells farther than the ghost reach of the mesh.
                    std::array<bool, Mesh::dim> is_not_shifted;
                    for (std::size_t d = 0; d < Mesh::dim; ++d)
                    {
                        is_not_shifted[d] = shift[d] == 0;
                    }
                    auto ghosts_of = [&](const auto& cells, std::size_t coarse_level)
                    {
                        return intersection(
                            nestedExpand(translate(cells, shift).on(coarse_level), pred_radius),
                            union_(mesh.subdomain(coarse_level),
                                   difference(expand(mesh.subdomain(coarse_level), pred_radius, is_not_shifted), mesh.domain(coarse_level))));
                    };
                    add_ghosts_below(
                        cell_list,
                        level,
                        [&](std::size_t coarse_level)
                        {
                            return ghosts_of(source[mesh_id_t::cells][level], coarse_level);
                        },
                        [&](std::size_t coarse_level)
                        {
                            return ghosts_of(source[mesh_id_t::cells_and_ghosts][level], coarse_level);
                        });
                });
        }

        // Adds the ghosts needed to compute the details at one and two levels below each cell. Reads
        // cells_and_ghosts, which holds the cells of each rank and their scheme ghosts.
        template <class Mesh, class CellList, class Filter>
        void add_mr_prediction_ghosts(Mesh& mesh,
                                      CellList& cell_list,
                                      const Filter& filter,
                                      const std::vector<DirectionVector<Mesh::dim>>& directions)
        {
            add_own_prediction_ghosts(mesh, cell_list);
            mesh.update_meshid_neighbour(Mesh::mesh_id_t::cells_and_ghosts);
            add_neighbour_prediction_ghosts(mesh, cell_list, filter);
            add_periodic_prediction_ghosts(mesh, cell_list, filter, directions);
        }

        // Some of the ghosts added by the prediction or the stencil of the scheme can be computed by projection
        // as described in the following figure (1D example):
        //
        // other levels      ||||||||
        //
        // level 2       |-|-|.|.|.|                   |-| cells
        //                                             |.| ghost cells added by the prediction
        // level 1           |---|...|...|
        //
        // We can observe that the first ghost cell on the right of the cell at level 1 can be computed by projection
        // from level 2. But we only have one ghost cell at level 2, so we need to add the other one to have enough information
        //
        // level 2       |-|-|.|.|.|.|                 |-| cells
        //                                             |.| ghost cells added by the prediction
        // level 1           |---|...|...|
        //
        // Fills proj_cells with the cells computed by projection. Going from coarse to fine, each level of
        // reference is updated before it is read: the ghosts added at a level can need others at the next one.
        template <class Mesh, class CellList>
        void add_mr_projection_ghosts(Mesh& mesh, CellList& cell_list)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            using lcl_type  = typename Mesh::lcl_type;

            mesh[mesh_id_t::reference] = {cell_list, false};

            for_each_level(mesh[mesh_id_t::reference],
                           [&](auto level)
                           {
                               lcl_type& lcl = cell_list[level + 1];
                               lcl_type lcl_proj{level};
                               auto expr = intersection(mesh[mesh_id_t::reference][level], mesh.get_union()[level]);

                               expr(
                                   [&](const auto& interval, const auto& index_yz)
                                   {
                                       static_nested_loop<Mesh::dim - 1, 0, 2>(
                                           [&](auto s)
                                           {
                                               lcl[(index_yz << 1) + s].add_interval(interval << 1);
                                           });
                                       lcl_proj[index_yz].add_interval(interval);
                                   });
                               mesh[mesh_id_t::reference][level + 1] = lcl;
                               mesh[mesh_id_t::proj_cells][level]    = lcl_proj;
                           });
        }

        // Builds the ghosts of a multiresolution mesh from its cells and from those of its neighbours. The
        // cells of the neighbours and the periodic images give ghosts only where `filter` says they can
        // (see GhostReachFilter): the set expressions on the others are not traversed.
        template <class Mesh, class Filter>
        void build_mr_sub_mesh(Mesh& mesh, const Filter& filter)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;

            const int max_stencil_radius = mesh.max_stencil_radius();
            const auto directions        = periodic_directions(mesh);
            typename Mesh::cl_type cell_list(mesh.origin_point(), mesh.scaling_factor());

            // Example with max_stencil_radius = 1
            //
            // level 2                       |.|-|-|-|-|-|-|.|                   |-| cells
            //                                                                   |.| ghost cells
            //
            // level 1             |...|---|---|...|   |...|---|---|...|
            //
            // level 0 |.......|-------|.......|           |.......|-------|.......|
            //
            add_expanded_cells(cell_list, mesh[mesh_id_t::cells], max_stencil_radius);
            // Only the own cells and their scheme ghosts: the prediction ghosts are built from them, and
            // those of the cells of the other ranks are added from the cells_and_ghosts of these ranks.
            mesh[mesh_id_t::cells_and_ghosts] = {cell_list, false};

            add_neighbour_scheme_ghosts(mesh, cell_list, filter, max_stencil_radius);
            add_periodic_scheme_ghosts(mesh, cell_list, filter, directions, max_stencil_radius);

            // a uniform mesh has no detail to compute
            if (mesh.max_level() != mesh.min_level())
            {
                add_mr_prediction_ghosts(mesh, cell_list, filter, directions);
                add_mr_projection_ghosts(mesh, cell_list);
            }
            mesh[mesh_id_t::reference] = {cell_list, false};
        }
    }

    template <class Config>
    SAMURAI_INLINE void MRMesh<Config>::update_sub_mesh_impl()
    {
        ScopedTimer timer_mesh("update_sub_mesh");
        detail::build_mr_sub_mesh(*this, detail::GhostReachFilter<self_type>(*this, this->ghost_reach()));
    }

    namespace detail
    {
        // Configuration held by every mesh the samurai::mra factories build.
        template <class mesh_config_t>
        auto mr_mesh_config(const mesh_config_t& cfg)
        {
            auto mesh_cfg = cfg;
            mesh_cfg.parse_args();
            mesh_cfg.start_level(mesh_cfg.max_level());
            return mesh_cfg;
        }
    }

    namespace mra
    {
        // Create a mesh without cells that holds the configuration, to be filled later
        // by assignment or by samurai::load.
        template <class mesh_config_t>
        auto make_empty_mesh(const mesh_config_t& cfg)
        {
            return MRMesh<mesh_config_t>(detail::mr_mesh_config(cfg));
        }

        template <class mesh_config_t>
        auto make_mesh(const typename MRMesh<mesh_config_t>::cl_type& cl, const mesh_config_t& cfg)
        {
            return MRMesh<mesh_config_t>(cl, detail::mr_mesh_config(cfg));
        }

        template <class mesh_config_t>
        auto make_mesh(const typename MRMesh<mesh_config_t>::ca_type& ca, const mesh_config_t& cfg)
        {
            return MRMesh<mesh_config_t>(ca, detail::mr_mesh_config(cfg));
        }

        template <class mesh_config_t>
        auto make_mesh(const samurai::Box<double, mesh_config_t::dim>& b, const mesh_config_t& cfg)
        {
            return MRMesh<mesh_config_t>(b, detail::mr_mesh_config(cfg));
        }

        template <class mesh_config_t>
        auto make_mesh(const samurai::DomainBuilder<mesh_config_t::dim>& domain_builder, const mesh_config_t& cfg)
        {
            return MRMesh<mesh_config_t>(domain_builder, detail::mr_mesh_config(cfg));
        }
    }
} // namespace samurai

// Not part of the API reference.
/// @cond
template <>
struct fmt::formatter<samurai::MRMeshId> : formatter<string_view>
{
    // parse is inherited from formatter<string_view>.
    template <typename FormatContext>
    auto format(samurai::MRMeshId c, FormatContext& ctx) const
    {
        string_view name = "unknown";
        switch (c)
        {
            case samurai::MRMeshId::cells:
                name = "cells";
                break;
            case samurai::MRMeshId::cells_and_ghosts:
                name = "cells and ghosts";
                break;
            case samurai::MRMeshId::proj_cells:
                name = "projection cells";
                break;
            case samurai::MRMeshId::union_cells:
                name = "union cells";
                break;
            case samurai::MRMeshId::reference:
                name = "reference";
                break;
            case samurai::MRMeshId::count:
                name = "count";
                break;
        }
        return formatter<string_view>::format(name, ctx);
    }
};

/// @endcond
