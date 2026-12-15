// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <iterator>

#include <fmt/format.h>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xview.hpp>

// #include "../algorithm/graduation.hpp"
#include "../algorithm/graduation.hpp"
#include "../box.hpp"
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

    template <class Config>
    SAMURAI_INLINE void MRMesh<Config>::update_sub_mesh_impl()
    {
        ScopedTimer timer_mesh("update_sub_mesh");

        cl_type cell_list(this->origin_point(), this->scaling_factor());

        // Construction of ghost cells
        // ===========================
        //
        // Example with max_stencil_width = 1
        //
        // level 2                       |.|-|-|-|-|-|-|.|                   |-| cells
        //                                                                   |.| ghost cells
        //
        // level 1             |...|---|---|...|   |...|---|---|...|
        //
        // level 0 |.......|-------|.......|           |.......|-------|.......|
        //
        for_each_interval(this->cells()[mesh_id_t::cells],
                          [&](std::size_t level, const auto& interval, const auto& index_yz)
                          {
                              lcl_type& lcl = cell_list[level];
                              static_nested_loop<dim - 1>(
                                  -max_stencil_radius(),
                                  max_stencil_radius() + 1,
                                  [&](auto stencil)
                                  {
                                      auto index = xt::eval(index_yz + stencil);
                                      lcl[index].add_interval({interval.start - max_stencil_radius(), interval.end + max_stencil_radius()});
                                  });
                          });
        this->cells()[mesh_id_t::cells_and_ghosts] = {cell_list, false};

        // Periodicity: the directions to move the cells on the other side of the domain.
        std::vector<DirectionVector<dim>> directions;
        if (this->is_periodic())
        {
            std::array<int, dim> nb_cells_finest_level;
            const auto min_indices = this->domain_min_indices();
            const auto max_indices = this->domain_max_indices();

            for (size_t d = 0; d != max_indices.size(); ++d)
            {
                nb_cells_finest_level[d] = max_indices[d] - min_indices[d];
            }
            directions = detail::get_periodic_directions(nb_cells_finest_level, 0, this->periodicity());
        }

        // The cells of the neighbours and the periodic images of the cells of any rank give ghosts to
        // this rank only where they come close to its subdomain, and most of them do not: the images of
        // the cells of a rank that holds no cell near a periodic face, a neighbour through a corner at
        // the levels it holds far from the corner. Finding that a set expression is empty still walks
        // its rows, so a set expression on such cells is traversed only if their box at the level,
        // translated, is within the ghost reach of the box of the subdomain at the level: 2 R cells for
        // the scheme ghosts (both sides are expanded by R = max_stencil_radius()), R + 4 P + 2 and
        // 4 P + 3 cells for the prediction ghosts one and two levels below (P =
        // prediction_stencil_radius, with the outward rounding of the set projection; one level below,
        // the ghosts outside the domain are kept up to P cells from the subdomain), all bounded by
        // 2 R + 4 P + 4, the reach the neighbourhood is found with (see ghost_physical_reach()).
        const long long reach  = (2LL * max_stencil_radius()) + (4LL * config_t::prediction_stencil_radius) + 4;
        const bool needs_boxes = !directions.empty() || !this->mpi_neighbourhood().empty();
        LevelBoundingBoxes own_boxes;
        LevelBoundingBoxes subdomain_boxes;
        std::vector<LevelBoundingBoxes> neighbour_boxes;
        if (needs_boxes)
        {
            own_boxes = level_bounding_boxes(this->cells()[mesh_id_t::cells]);
            // the mesh holds the boxes of its subdomain when there are several ranks
            subdomain_boxes = this->subdomain_boxes();
            if (subdomain_boxes.empty())
            {
                subdomain_boxes.resize(ca_type::max_size + 1);
                for (std::size_t level = 0; level < subdomain_boxes.size(); ++level)
                {
                    subdomain_boxes[level] = bounding_box(this->subdomain(level));
                }
            }
            neighbour_boxes.reserve(this->mpi_neighbourhood().size());
            std::transform(this->mpi_neighbourhood().begin(),
                           this->mpi_neighbourhood().end(),
                           std::back_inserter(neighbour_boxes),
                           [](const auto& neighbour)
                           {
                               return level_bounding_boxes(neighbour.mesh[mesh_id_t::cells]);
                           });
        }
        // Whether the cells of `level` whose boxes are `boxes`, translated by `shift`, can give a ghost
        // to this rank.
        const auto can_reach = [&](const LevelBoundingBoxes& boxes, std::size_t level, const DirectionVector<dim>& shift)
        {
            return is_near<dim>(boxes[level], shift, subdomain_boxes[level], reach);
        };
        DirectionVector<dim> no_shift;
        no_shift.fill(0);

        // Manage neighbourhood for MPI
        // ==============================
        // We do the same with the subdomains of the neighbouring processes
        // to be sure that we have all the ghost cells and the cells at the interface
        // with the other processes.
        for (std::size_t k = 0; k < this->mpi_neighbourhood().size(); ++k)
        {
            const auto& neighbour = this->mpi_neighbourhood()[k];
            for_each_level(neighbour.mesh[mesh_id_t::cells],
                           [&](std::size_t level)
                           {
                               if (!can_reach(neighbour_boxes[k], level, no_shift))
                               {
                                   return;
                               }
                               lcl_type& lcl = cell_list[level];
                               auto set      = intersection(nestedExpand(neighbour.mesh[mesh_id_t::cells][level], max_stencil_radius()),
                                                       nestedExpand(this->subdomain(level), max_stencil_radius()));
                               set(
                                   [&](const auto& interval, const auto& index)
                                   {
                                       lcl[index].add_interval(interval);
                                   });
                           });
        }

        // Manage periodicity
        // ===================
        // This process is similar to the MPI one, but the cells are first moved on the other side of the domain.
        auto add_periodic_cells = [&](const auto& subset, const LevelBoundingBoxes& boxes, auto level)
        {
            lcl_type& lcl     = cell_list[level];
            const int delta_l = int(this->domain().level() - level);

            for (const auto& d : directions)
            {
                const DirectionVector<dim> shift = d >> delta_l;
                if (!can_reach(boxes, level, shift))
                {
                    continue;
                }
                auto set = intersection(nestedExpand(translate(subset, shift), this->cfg().max_stencil_radius()),
                                        nestedExpand(this->subdomain(level), this->cfg().max_stencil_radius()));
                set(
                    [&](const auto& interval, const auto& index)
                    {
                        lcl[index].add_interval(interval);
                    });
            }
        };

        // ghost cells are added by translating the mesh on the different periodic directions
        // and intersecting with the subdomain
        for_each_level(this->cells()[mesh_id_t::cells],
                       [&](std::size_t level)
                       {
                           add_periodic_cells(this->cells()[mesh_id_t::cells][level], own_boxes, level);
                       });

        // We do the same with the subdomains of the neighbouring processes
        for (std::size_t k = 0; k < this->mpi_neighbourhood().size(); ++k)
        {
            const auto& neighbour = this->mpi_neighbourhood()[k];
            for_each_level(neighbour.mesh[mesh_id_t::cells],
                           [&](std::size_t level)
                           {
                               add_periodic_cells(neighbour.mesh[mesh_id_t::cells][level], neighbour_boxes[k], level);
                           });
        }

        // Add cells for the MRA to be able to compute the details at one and two levels below each cells.
        // The prediction operator gives the number of ghost cells to add in each direction.
        if (this->max_level() != this->min_level())
        {
            constexpr auto pred_radius = config_t::prediction_stencil_radius;

            // A cell at `level` needs the prediction ghosts of its parent at level - 1 and of its
            // grandparent at level - 2. Those levels exist only for level >= 1 and level >= 2: a cell at
            // level 0 has no coarser level, so it adds nothing. The subsets are built by the factories
            // only for the coarse levels that exist, so that no level ever underflows.
            auto add_prediction_ghosts = [&](std::size_t level, auto&& cells_below, auto&& cells_and_ghosts_below)
            {
                if (level >= 1)
                {
                    lcl_type& lcl_m1 = cell_list[level - 1];
                    cells_and_ghosts_below(level - 1)(
                        [&](const auto& interval, const auto& index_yz)
                        {
                            lcl_m1[index_yz].add_interval(interval);
                        });
                }
                if (level >= 2)
                {
                    lcl_type& lcl_m2 = cell_list[level - 2];
                    cells_below(level - 2)(
                        [&](const auto& interval, const auto& index_yz)
                        {
                            lcl_m2[index_yz].add_interval(interval);
                        });
                }
            };

            // The prediction ghosts that the periodic images of cells of `level` give to this rank: those
            // in its subdomain. `cells` and `cells_and_ghosts` are set expressions at `level`; the
            // subdomain at a coarse level is read from its pyramid.
            auto add_prediction_ghosts_in_subdomain = [&](std::size_t level, const auto& cells, const auto& cells_and_ghosts)
            {
                add_prediction_ghosts(
                    level,
                    [&](std::size_t coarse_level)
                    {
                        return intersection(nestedExpand(cells.on(coarse_level), pred_radius), this->subdomain(coarse_level));
                    },
                    [&](std::size_t coarse_level)
                    {
                        return intersection(nestedExpand(cells_and_ghosts.on(coarse_level), pred_radius), this->subdomain(coarse_level));
                    });
            };

            for_each_level(
                this->cells()[mesh_id_t::cells],
                [&](std::size_t level)
                {
                    // own part
                    add_prediction_ghosts(
                        level,
                        [&](std::size_t coarse_level)
                        {
                            return nestedExpand(self(this->cells()[mesh_id_t::cells][level]).on(coarse_level), pred_radius);
                        },
                        [&](std::size_t coarse_level)
                        {
                            return intersection(
                                nestedExpand(self(this->cells()[mesh_id_t::cells_and_ghosts][level]).on(coarse_level), pred_radius),
                                nestedExpand(this->subdomain(coarse_level), pred_radius));
                        });

                    // periodic part
                    const int delta_l = int(this->domain().level() - level);
                    for (const auto& d : directions)
                    {
                        const DirectionVector<dim> shift = d >> delta_l;
                        if (can_reach(own_boxes, level, shift))
                        {
                            add_prediction_ghosts_in_subdomain(level,
                                                               translate(this->cells()[mesh_id_t::cells][level], shift),
                                                               translate(this->cells()[mesh_id_t::cells_and_ghosts][level], shift));
                        }
                    }
                });

            // mpi part
            this->update_meshid_neighbour(mesh_id_t::cells_and_ghosts);
            for (std::size_t k = 0; k < this->mpi_neighbourhood().size(); ++k)
            {
                const auto& neighbour = this->mpi_neighbourhood()[k];
                for_each_level(
                    neighbour.mesh[mesh_id_t::cells],
                    [&](std::size_t level)
                    {
                        const auto& cells            = neighbour.mesh[mesh_id_t::cells][level];
                        const auto& cells_and_ghosts = neighbour.mesh[mesh_id_t::cells_and_ghosts][level];
                        if (can_reach(neighbour_boxes[k], level, no_shift))
                        {
                            add_prediction_ghosts(
                                level,
                                [&](std::size_t coarse_level)
                                {
                                    return intersection(nestedExpand(self(cells).on(coarse_level), pred_radius),
                                                        this->subdomain(coarse_level));
                                },
                                [&](std::size_t coarse_level)
                                {
                                    // Outside the domain, the ghosts within the prediction radius of the
                                    // subdomain, as for the own part: such a ghost lies in no subdomain, and a
                                    // rank whose cells are farther away does not keep it (see the own part).
                                    return intersection(nestedExpand(self(cells_and_ghosts).on(coarse_level), pred_radius),
                                                        union_(this->subdomain(coarse_level),
                                                               difference(nestedExpand(this->subdomain(coarse_level), pred_radius),
                                                                          this->domain(coarse_level))));
                                });
                        }

                        const int delta_l = int(this->domain().level() - level);
                        for (const auto& d : directions)
                        {
                            const DirectionVector<dim> shift = d >> delta_l;
                            if (can_reach(neighbour_boxes[k], level, shift))
                            {
                                add_prediction_ghosts_in_subdomain(level, translate(cells, shift), translate(cells_and_ghosts, shift));
                            }
                        }
                    });
            }

            this->cells()[mesh_id_t::reference] = {cell_list, false};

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
            for_each_level(this->cells()[mesh_id_t::reference],
                           [&](auto level)
                           {
                               lcl_type& lcl = cell_list[level + 1];
                               lcl_type lcl_proj{level};
                               auto expr = intersection(this->cells()[mesh_id_t::reference][level], this->get_union()[level]);

                               expr(
                                   [&](const auto& interval, const auto& index_yz)
                                   {
                                       static_nested_loop<dim - 1, 0, 2>(
                                           [&](auto s)
                                           {
                                               lcl[(index_yz << 1) + s].add_interval(interval << 1);
                                           });
                                       lcl_proj[index_yz].add_interval(interval);
                                   });
                               this->cells()[mesh_id_t::reference][level + 1] = lcl;
                               this->cells()[mesh_id_t::proj_cells][level]    = lcl_proj;
                           });
        }
        this->cells()[mesh_id_t::reference] = {cell_list, false};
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
