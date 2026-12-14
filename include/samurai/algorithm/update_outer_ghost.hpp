// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cassert>
#include <iostream>
#include <ranges>

#include "../algorithm.hpp"
#include "../bc/apply_field_bc.hpp"
#include "../bc/outer_ghost_tables.hpp"
#include "../tables.hpp"

#ifndef NDEBUG
#include "../io/hdf5.hpp"
#endif

namespace samurai
{
    namespace detail
    {
        // The number of ghost layers the B.C. of `field` fills.
        template <class Field>
        std::size_t bc_ghost_layers(const Field& field)
        {
            const int n_layers = field.get_bc().empty() ? field.mesh().max_stencil_radius() : field.get_bc().front()->stencil_size() / 2;
            return static_cast<std::size_t>(n_layers);
        }

        // The number of ghost layers of a level that the B.C. ghosts of the
        // level above cover: two fine layers per coarse layer. Outside a
        // domain that is not a box, half the ghost width whatever the B.C.,
        // so that each direction fills its outer_ghost_layers layers below the
        // min level (see outer_ghost_layers).
        template <class Field>
        std::size_t bc_projection_layers(const Field& field)
        {
            const auto& mesh = field.mesh();
            if (!mesh.domain().is_box())
            {
                return static_cast<std::size_t>(mesh.ghost_width() + 1) / 2;
            }
            return (bc_ghost_layers(field) + 1) / 2;
        }

        // The prediction of the B.C. ghosts outside a domain that is not a box:
        // the parents in half the ghost width, their children within the
        // ghost width of the faces, whatever the B.C. (see bc_prediction_table).
        // 0 on a box domain, whose prediction keeps the layers of the B.C.
        template <class Field>
        std::size_t prediction_outer_width(const Field& field)
        {
            return field.mesh().domain().is_box() ? 0 : static_cast<std::size_t>(field.mesh().ghost_width());
        }

        template <class Field>
        void project_bc_layer(std::size_t proj_level, const DirectionVector<Field::dim>& direction, std::size_t layer, Field& field)
        {
            const auto& mesh = field.mesh();
            assert(layer > 0 && layer <= static_cast<std::size_t>(mesh.max_stencil_radius()));

            for_each_entry(mesh,
                           bc_projection_table<Field::dim>()(proj_level, direction, layer),
                           [&](const ChildrenEntry& e)
                           {
#if !defined(NDEBUG) && !defined(SAMURAI_WITH_MPI)
                               // It can happen in normal conditions if the domain has a hole, so only a box domain raises an error.
                               if (e.children.empty() && mesh.domain().is_box())
                               {
                                   std::cerr << "No children found for the ghost of " << describe_cell(mesh, e.cell.index)
                                             << " during the projection of the B.C. into level " << proj_level << std::endl;
                                   save(fs::current_path(), "update_ghosts", {true, true}, mesh, field);
                                   assert(false);
                               }
#endif
                               project_children(field, e);
                           });
        }

        /**
         * Project the B.C. ghosts of proj_level + 1 in `direction` to proj_level:
         * each ghost gets the mean of its children, layer by layer.
         * For instance, if the B.C. fills 3 ghost layers, then 3 fine boundary ghosts overlap 2 coarse ghosts.
         * Note that since we want to project the B.C. two levels down, it is done in two steps:
         * - the B.C. is projected onto the lower ghosts
         * - those lower ghosts are projected onto the even lower ghosts
         */
        template <class Field>
        void project_bc_layers(std::size_t proj_level, const DirectionVector<Field::dim>& direction, Field& field)
        {
            for (std::size_t layer = 1; layer <= bc_projection_layers(field); ++layer)
            {
                project_bc_layer(proj_level, direction, layer, field);
            }
        }
    }

    template <class Field>
    void project_bc(std::size_t proj_level, const DirectionVector<Field::dim>& direction, int layer, Field& field)
    {
        assert(layer > 0);
        detail::project_bc_layer(proj_level, direction, static_cast<std::size_t>(layer), field);
    }

    // Projects the B.C. from level + 1 to level in every non-periodic direction (see detail::project_bc_layers).
    template <class Field>
    void project_bc(std::size_t level, Field& field)
    {
        auto& mesh = field.mesh();

        if (level < mesh.max_level() && level >= (mesh.min_level() > 0 ? mesh.min_level() - 1 : 0))
        {
            for_each_cartesian_direction<Field::dim>(
                [&](auto direction_index, const auto& direction)
                {
                    if (!mesh.is_periodic(direction_index))
                    {
                        detail::project_bc_layers(level, direction, field);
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

    // Prediction of order 0 of the B.C. ghosts at pred_level - 1 to their
    // children at pred_level: each ghost takes the value of its parent.
    template <class Field>
    void predict_bc(std::size_t pred_level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        const auto bc_ghosts     = detail::bc_prediction_table<Field::dim>();
        const auto outer_width   = detail::prediction_outer_width(field);
        const auto parent_layers = outer_width == 0 ? detail::bc_ghost_layers(field) : (outer_width + 1) / 2;
        for_each_entry(field.mesh(),
                       bc_ghosts(pred_level, direction, parent_layers, outer_width),
                       [&](const auto& parent_and_ghost)
                       {
                           detail::stop_on_nan(field, parent_and_ghost[0], parent_and_ghost[1], "prediction of the B.C.");
                           detail::copy_entry(field, parent_and_ghost);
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
        for (std::size_t delta_l = 1; delta_l <= 2; ++delta_l) // lower level (1 or 2)
        {
            const auto proj_level = level - delta_l;
            for_each_entry(field.mesh(),
                           detail::corner_below_table<Field::dim>()(proj_level, direction, delta_l),
                           [&](const auto& child_and_ghost)
                           {
                               detail::copy_entry(field, child_and_ghost);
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

        // Direction after direction, project the B.C. from the level above,
        // apply it at the same level as the cells, fill the ghost layers
        // beyond those of the B.C. by polynomial extrapolation, and predict
        // them to the level above.
        // At a re-entrant corner, where the outer layers of several directions
        // overlap, the direction that writes the ghost last gives its value
        // whatever the B.C.: it is the rule that tells which rank fills such a
        // ghost under MPI (see outer_layers_given_by_directions).
        for_each_cartesian_direction<dim>(
            [&](auto direction_index, const auto& direction)
            {
                if (!mesh.is_periodic(direction_index))
                {
                    if (level < mesh.max_level())
                    {
                        // Project the B.C. from level+1 to level
                        detail::project_bc_layers(level, direction, field);
                    }
                    if (level >= mesh.min_level())
                    {
                        // Apply the B.C. at the same level as the cells
                        apply_field_bc(level, direction, field);
                    }
                    if (level >= mesh.min_level())
                    {
                        // If the B.C. doesn't fill all the ghost layers, we use polynomial extrapolation
                        // to fill the remaining layers
                        update_further_ghosts_by_polynomial_extrapolation(level, direction, field);
                    }
                    if (level < mesh.max_level() && level >= mesh.min_level())
                    {
                        // Predict the B.C. to level+1 (prediction of order 0, which is the same as a projection).
                        // After the extrapolation: outside a domain that is not a box, the parents lie in half
                        // the ghost width, beyond the layers of the B.C. when it fills fewer, and must hold the
                        // value of this direction, not the one an earlier direction left at a re-entrant corner,
                        // which another rank computes under MPI.
                        predict_bc(level + 1, direction, field);
                    }
                }
            });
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
