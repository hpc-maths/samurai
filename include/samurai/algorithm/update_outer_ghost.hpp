// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <ranges>
#include <span>
#include <sstream>
#include <string>

#include "../algorithm.hpp"
#include "../bc/apply_field_bc.hpp"

#ifndef NDEBUG
#include "../io/hdf5.hpp"
#endif
#include "../tables.hpp"
#include "../tables/entry_table.hpp"

namespace samurai
{
    namespace detail
    {
        // The number of ghost layers the B.C. of `field` fills.
        template <class Field>
        int bc_ghost_layers(Field& field)
        {
            return field.get_bc().empty() ? field.mesh().max_stencil_radius() : static_cast<int>(field.get_bc().front()->stencil_size()) / 2;
        }

        // On a domain with a hole, project_bc and predict_bc leave to the B.C.
        // the ghosts it fills in other directions: the number of layers left
        // out, 0 on a box domain.
        template <class Field>
        std::size_t bc_ghost_layers_left_out(Field& field)
        {
            return field.mesh().domain().is_box() ? std::size_t{0} : static_cast<std::size_t>(bc_ghost_layers(field));
        }

        // The cells of `ghosts`, without those within `n_left_out` cells of the
        // boundary of `level` in any direction, as a level cell array.
        template <class Mesh, class Set>
        auto without_left_out_ghosts(const Mesh& mesh, std::size_t level, std::size_t n_left_out, const Set& ghosts)
        {
            using lca_t = typename Mesh::lca_type;
            if (n_left_out == 0)
            {
                return lca_t(ghosts);
            }
            return lca_t(difference(ghosts, domain_boundary_outer_layer(mesh, level, static_cast<int>(n_left_out))));
        }

        // The ghosts of `level` in the layer `layer` outside the domain in
        // `direction`, facing the union: those project_bc fills with the mean
        // of their children.
        template <class Mesh, std::size_t dim>
        auto bc_projection_ghosts(const Mesh& mesh, std::size_t level, const DirectionVector<dim>& direction, std::size_t layer)
        {
            using mesh_id_t         = typename Mesh::mesh_id_t;
            const auto signed_layer = static_cast<int>(layer);
            // only the layer `layer`: the closer ones are removed with the domain translated by (layer - 1) * direction
            auto outside_layer = difference(translate(mesh.get_union()[level], signed_layer * direction),
                                            translate(mesh.domain(level), (signed_layer - 1) * direction));
            return intersection(outside_layer, mesh[mesh_id_t::reference][level]).on(level);
        }

        // These ghosts with their children at level + 1 or, when they have
        // none there, at level + 2. On a box domain.
        template <std::size_t dim>
        auto bc_projection_table()
        {
            return children_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& direction, std::size_t layer)
                {
                    return bc_projection_ghosts(mesh, level, direction, layer);
                },
                2);
        }

        // The same, without the n_left_out layers of bc_ghost_layers_left_out:
        // on a domain with a hole.
        template <std::size_t dim>
        auto bc_projection_left_out_table()
        {
            return children_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& direction, std::size_t layer, std::size_t n_left_out)
                {
                    return without_left_out_ghosts(mesh, level, n_left_out, bc_projection_ghosts(mesh, level, direction, layer));
                },
                2);
        }

        // The sum of the children from 0, divided by their number.
        template <class Field>
        SAMURAI_INLINE void project_children(Field& field, const ChildrenEntry& e)
        {
            for (auto c : e.children)
            {
                stop_on_nan(field, c, e.cell, "projection of the B.C.");
            }
            auto sum = std::accumulate(e.children.begin(),
                                       e.children.end(),
                                       zero_value(field),
                                       [&](auto partial, CellRef c)
                                       {
                                           partial += field[c];
                                           return partial;
                                       });
            if (!e.children.empty())
            {
                sum /= static_cast<typename Field::value_type>(e.children.size());
            }
            field[e.cell] = sum;
        }
    }

    template <class Field>
    void project_bc(std::size_t proj_level, const DirectionVector<Field::dim>& direction, int layer, Field& field)
    {
        const auto& mesh = field.mesh();

        assert(layer > 0 && layer <= mesh.max_stencil_radius());

        auto project = [&](const ChildrenEntry& e)
        {
#if !defined(NDEBUG) && !defined(SAMURAI_WITH_MPI)
            // It can happen in normal conditions if the domain has a hole, so only a box domain raises an error.
            if (e.children.empty() && mesh.domain().is_box())
            {
                std::cerr << "No children found for the ghost of " << detail::describe_cell(mesh, e.cell.index)
                          << " during the projection of the B.C. into level " << proj_level << std::endl;
                save(fs::current_path(), "update_ghosts", {true, true}, mesh, field);
                assert(false);
            }
#endif
            detail::project_children(field, e);
        };
        const DirectionVector<Field::dim> dir(direction);
        const auto n_left_out = detail::bc_ghost_layers_left_out(field);
        if (n_left_out == 0)
        {
            for_each_entry(mesh, detail::bc_projection_table<Field::dim>()(proj_level, dir, static_cast<std::size_t>(layer)), project);
        }
        else
        {
            for_each_entry(mesh,
                           detail::bc_projection_left_out_table<Field::dim>()(proj_level, dir, static_cast<std::size_t>(layer), n_left_out),
                           project);
        }
    }

    /**
     * Project the B.C. from level+1 to level:
     * For projection ghost, we compute the average of its children,
     * and we do that layer by layer.
     * For instance, if the B.C. fills 3 ghost layers, then 3 fine boundary ghosts overlap 2 coarse ghosts.
     * Note that since we want to project the B.C. two levels down, it is done in two steps:
     * - the B.C. is projected onto the lower ghosts
     * - those lower ghosts are projected onto the even lower ghosts
     */
    template <class Field>
    void project_bc(std::size_t level, Field& field)
    {
        auto& mesh = field.mesh();

        if (level < mesh.max_level() && level >= (mesh.min_level() > 0 ? mesh.min_level() - 1 : 0))
        {
            const int n_bc_ghosts      = detail::bc_ghost_layers(field);
            const int max_coarse_layer = (n_bc_ghosts + 1) / 2;

            for_each_cartesian_direction<Field::dim>(
                [&](auto direction_index, const auto& direction)
                {
                    if (!mesh.is_periodic(direction_index))
                    {
                        for (int layer = 1; layer <= max_coarse_layer; ++layer)
                        {
                            project_bc(level, direction, layer, field);
                        }
                    }
                });
        }
    }

    template <class Field, class... Fields>
    void project_bc(std::size_t level, Field& field, Fields&... other_fields)
    {
        project_bc(level, field);
        project_bc(level, other_fields...);
    }

    namespace detail
    {
        // The ghosts of `level` below the n_layers layers of B.C. ghosts at
        // level - 1 outside the domain in `direction`, each after its parent:
        // those predict_bc copies from their parent, without the n_left_out
        // layers of bc_ghost_layers_left_out.
        template <std::size_t dim>
        auto bc_prediction_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& direction, std::size_t n_layers, std::size_t n_left_out)
                {
                    using mesh_id_t      = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    const auto bc_ghosts = domain_boundary_outer_layer(mesh, level - 1, direction, static_cast<int>(n_layers));
                    return without_left_out_ghosts(mesh,
                                                   level,
                                                   n_left_out,
                                                   intersection(bc_ghosts, mesh[mesh_id_t::reference][level]).on(level));
                },
                [](std::size_t, const DirectionVector<dim>&, std::size_t, std::size_t)
                {
                    LevelStencil<2, dim> stencil{
                        {-1, 0},
                        {}
                    }; // the parent, then the ghost
                    stencil.offsets.fill(0);
                    return stencil;
                });
        }

        // The corner ghosts at level - delta_l below the outer corner ghosts
        // of `level` in the diagonal `direction`, each after the cell it is
        // copied from: its corner-most child at `level`, when it exists.
        template <std::size_t dim>
        auto corner_below_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t proj_level, const DirectionVector<dim>& dir, std::size_t delta)
                {
                    using mesh_id_t        = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    const auto level       = proj_level + delta;
                    auto fine_inner_corner = self(mesh.corner(dir)).on(level);
                    auto fine_outer_corner = intersection(translate(fine_inner_corner, dir), mesh[mesh_id_t::reference][level]);
                    return intersection(fine_outer_corner.on(proj_level), mesh[mesh_id_t::reference][proj_level]).on(proj_level);
                },
                [](std::size_t, const DirectionVector<dim>& dir, std::size_t delta)
                {
                    LevelStencil<2, dim> stencil{
                        {static_cast<int>(delta), 0},
                        {}
                    };
                    stencil.offsets.fill(0);
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        stencil.offsets(0, d) = dir[d] == -1 ? (1 << delta) - 1 : 0;
                    }
                    return stencil;
                },
                MissingCells::skip);
        }
    }

    // Prediction of order 0 of the B.C. ghosts at pred_level - 1 to their
    // children at pred_level: each ghost takes the value of its parent.
    template <class Field>
    void predict_bc(std::size_t pred_level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        const auto& mesh      = field.mesh();
        const auto n_left_out = detail::bc_ghost_layers_left_out(field);
        const auto n_layers   = static_cast<std::size_t>(detail::bc_ghost_layers(field));

        const auto bc_ghosts = detail::bc_prediction_table<Field::dim>();
        for_each_entry(mesh,
                       bc_ghosts(pred_level, DirectionVector<Field::dim>(direction), n_layers, n_left_out),
                       [&](const auto& s)
                       {
                           detail::stop_on_nan(field, s[0], s[1], "prediction of the B.C.");
                           detail::extrapolate_cells(field, s);
                       });
    }

    /**
     * This function projects the outer corner two levels down.
     */
    template <class Field>
    void project_corner_below(std::size_t level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        // A plain copy, left unchecked for NaN: the corner ghost it reads is
        // not always filled at this point (seen on adapted 3D meshes).
        if (level == 0)
        {
            return;
        }
        const DirectionVector<Field::dim> dir(direction);
        for (std::size_t delta_l = 1; delta_l <= 2; ++delta_l) // lower level (1 or 2)
        {
            const auto proj_level = level - delta_l;
            for_each_entry(field.mesh(),
                           detail::corner_below_table<Field::dim>()(proj_level, dir, delta_l),
                           [&](const auto& s)
                           {
                               detail::extrapolate_cells(field, s);
                           });
            if (proj_level == 0)
            {
                break;
            }
        }
    }

    // Field projection of the corner ghosts at `level` to level-1 and level-2,
    // in every non-periodic diagonal direction.
    template <class Field>
    void project_outer_corners_below(std::size_t level, Field& field)
    {
        constexpr std::size_t dim = Field::dim;
        auto& mesh                = field.mesh();
        if constexpr (dim > 1)
        {
            if (level <= mesh.max_level() && level >= mesh.min_level())
            {
                for_each_diagonal_direction<dim>(
                    [&](auto& direction)
                    {
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            if (direction[d] != 0 && mesh.is_periodic(d))
                            {
                                return;
                            }
                        }
                        project_corner_below(level, direction, field);
                    });
            }
        }
    }

    template <class Field, class... Fields>
    void project_outer_corners_below(std::size_t level, Field& field, Fields&... fields)
    {
        project_outer_corners_below(level, field);
        (project_outer_corners_below(level, fields), ...);
    }

    template <class Field>
    void update_outer_ghosts(std::size_t level, Field& field)
    {
        static_assert(Field::mesh_t::config_t::prediction_stencil_radius <= 1);

        constexpr std::size_t dim = Field::dim;

        auto& mesh = field.mesh();

        // Project outer corners two levels down
        if constexpr (dim > 1)
        {
            if (level <= mesh.max_level() && level >= mesh.min_level())
            {
                for_each_diagonal_direction<dim>(
                    [&](auto& direction)
                    {
                        // Skip if any non-zero component of the direction is periodic:
                        // a periodic direction has no real boundary, so no corner ghost to fill.
                        bool any_periodic = false;
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            if (direction[d] != 0 && mesh.is_periodic(d))
                            {
                                any_periodic = true;
                                break;
                            }
                        }
                        if (!any_periodic)
                        {
                            update_outer_corners_by_polynomial_extrapolation(level, direction, field);
                            // A boundary condition that owns the diagonal directions overwrites the
                            // extrapolation just applied (no FV condition does; an LBM reflection with
                            // diagonal velocities does). It runs BEFORE project_corner_below so that the
                            // value carried down to the coarser levels is the corrected one.
                            apply_field_bc_diagonal(level, direction, field);
                        }
                    });
            }
        }
        project_outer_corners_below(level, field);

        // Apply the B.C. at the same level as the cells and project below
        for_each_cartesian_direction<dim>(
            [&](auto direction_index, const auto& direction)
            {
                if (!mesh.is_periodic(direction_index))
                {
                    if (level < mesh.max_level())
                    {
                        // Project the B.C. from level+1 to level:
                        // For projection ghost, we compute the average of its children,
                        // and we do that layer by layer.
                        // For instance, if the B.C. fills 3 ghost layers, then 3 fine boundary ghosts overlap 2 coarse ghosts.
                        // Note that since we want to project the B.C. two levels down, it is done in two steps:
                        // - the B.C. is projected onto the lower ghosts
                        // - those lower ghosts are projected onto the even lower ghosts

                        const int n_bc_ghosts = detail::bc_ghost_layers(field);
                        int max_coarse_layer  = n_bc_ghosts % 2 == 0 ? n_bc_ghosts / 2 : (n_bc_ghosts + 1) / 2;
                        for (int layer = 1; layer <= max_coarse_layer; ++layer)
                        {
                            project_bc(level, direction, layer, field); // project from level+1 to level
                        }
                    }
                    if (level >= mesh.min_level())
                    {
                        // Apply the B.C. at the same level as the cells
                        apply_field_bc(level, direction, field);
                    }
                    if (level < mesh.max_level() && level >= mesh.min_level())
                    {
                        // Predict the B.C. to level+1 (prediction of order 0, which is the same as a projection)
                        predict_bc(level + 1, direction, field);
                    }

                    // // If the B.C. doesn't fill all the ghost layers, we use polynomial extrapolation
                    // // to fill the remaining layers
                    // update_further_ghosts_by_polynomial_extrapolation(level, direction, field);
                }
            });

        // If the B.C. doesn't fill all the ghost layers, we use polynomial extrapolation
        // to fill the remaining layers
        if (level >= mesh.min_level())
        {
            for_each_cartesian_direction<dim>(
                [&](auto direction_index, const auto& direction)
                {
                    if (!mesh.is_periodic(direction_index))
                    {
                        update_further_ghosts_by_polynomial_extrapolation(level, direction, field);
                    }
                });
        }
    }

    /**
     * Updates the outer ghosts:
     * - The outer corners are updated by polynomial extrapolation (and projected below)
     * - The B.C. are applied at the same level as the cells (and projected below)
     */
    template <class Field>
    void update_outer_ghosts(Field& field)
    {
        auto& mesh = field.mesh();

        const std::size_t lowest_level = mesh.min_level() > 0 ? mesh.min_level() - 1 : 0;
        for (const std::size_t level : std::views::iota(lowest_level, mesh.max_level() + 1) | std::views::reverse)
        {
            update_outer_ghosts(level, field);
        }
    }

    template <class Field, class... Fields>
    void update_outer_ghosts(Field& field, Fields&... fields)
    {
        update_outer_ghosts(field);
        update_outer_ghosts(fields...);
    }

    template <class Field, class... Fields>
    void update_outer_ghosts(std::size_t level, Field& field, Fields&... fields)
    {
        update_outer_ghosts(level, field);
        update_outer_ghosts(level, fields...);
    }
}
