// Copyright 2018-2027 the samurai's authors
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
        // Fills the ghosts of `level` that no finer ghost fills, because the domain is not a set of whole
        // cells of `level` there: linear extrapolation from the two cells before them, towards the domain,
        // or a copy of the cell before them where the domain is a single cell thick.
        template <class Field>
        void
        extrapolate_behind_incomplete_cells(std::size_t level, const DirectionVector<Field::dim>& direction, std::size_t layer, Field& field)
        {
            constexpr std::size_t dim = Field::dim;
            const auto& mesh          = field.mesh();
            for_each_entry(mesh, incomplete_cell_extrapolation_table<dim, 2>()(level, direction, layer), extrapolation_of(field));
            for_each_entry(mesh, incomplete_cell_extrapolation_table<dim, 3>()(level, direction, layer), extrapolation_of(field));
        }

        template <class Field>
        void project_bc_layer(std::size_t proj_level, const DirectionVector<Field::dim>& direction, std::size_t layer, Field& field)
        {
            const auto& mesh = field.mesh();
            assert(layer > 0 && layer <= static_cast<std::size_t>(mesh.max_stencil_radius()));

            [[maybe_unused]] bool childless = false;
            for_each_entry(mesh,
                           bc_projection_table<Field::dim>()(proj_level, direction, layer),
                           [&](const ChildrenEntry& e)
                           {
                               childless = childless || e.children.empty();
                               project_children(field, e);
                           });
#if !defined(NDEBUG) && !defined(SAMURAI_WITH_MPI)
            // A ghost without children is normal behind an incomplete cell of the domain. It can also happen
            // in normal conditions if the domain has a hole, so only a box domain raises an error.
            if (childless && mesh.domain().is_box())
            {
                const auto ghosts = childless_bc_ghosts(mesh, proj_level, direction, layer);
                auto unexpected   = difference(ghosts,
                                             translate(mesh.incomplete_domain_cells(proj_level), static_cast<int>(layer) * direction));
                if (!unexpected.empty())
                {
                    std::cerr << "No children found for some ghosts of the layer " << layer << " in the direction " << direction
                              << " during the projection of the B.C. into level " << proj_level << std::endl;
                    save(fs::current_path(), "update_ghosts", {true, true}, mesh, field);
                    assert(false);
                }
            }
#endif
            extrapolate_behind_incomplete_cells(proj_level, direction, layer, field);
        }

        /**
         * Project the B.C. ghosts of proj_level + 1 in `direction` to proj_level:
         * each ghost gets the mean of its children, layer by layer, over half the
         * ghost width whatever the B.C. (see outer_half_ghost_width). For instance,
         * with a ghost width of 3, the 3 fine ghost layers overlap 2 coarse ones.
         * Note that since we want to project the B.C. two levels down, it is done in two steps:
         * - the B.C. is projected onto the lower ghosts
         * - those lower ghosts are projected onto the even lower ghosts
         */
        template <class Field>
        void project_bc_layers(std::size_t proj_level, const DirectionVector<Field::dim>& direction, Field& field)
        {
            for (std::size_t layer = 1; layer <= outer_half_ghost_width(field.mesh()); ++layer)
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
    // children at pred_level: each ghost takes the value of its parent. The
    // parents lie in half the ghost width, their children within the ghost
    // width of the faces, whatever the B.C. (see bc_prediction_ghosts).
    template <class Field>
    void predict_bc(std::size_t pred_level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        for_each_entry(field.mesh(),
                       detail::bc_prediction_table<Field::dim>()(pred_level, direction),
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
                            if (level < mesh.max_level())
                            {
                                detail::extrapolate_behind_incomplete_cells(level, direction, 1, field);
                            }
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
        // ghost under MPI (see detail::outer_layers_given_by_directions). Each
        // step runs at the levels its predicate gives (detail::projects_bc_at,
        // applies_bc_at, predicts_bc_from), which the owner computation reads
        // too.
        for_each_cartesian_direction<dim>(
            [&](auto direction_index, const auto& direction)
            {
                if (!mesh.is_periodic(direction_index))
                {
                    if (detail::projects_bc_at(mesh, level))
                    {
                        // Project the B.C. from level+1 to level
                        detail::project_bc_layers(level, direction, field);
                    }
                    if (detail::applies_bc_at(mesh, level))
                    {
                        // Apply the B.C. at the same level as the cells, and fill the ghost layers it
                        // leaves by polynomial extrapolation
                        apply_field_bc(level, direction, field);
                        update_further_ghosts_by_polynomial_extrapolation(level, direction, field);
                    }
                    if (detail::predicts_bc_from(mesh, level))
                    {
                        // Predict the B.C. to level+1 (prediction of order 0, which is the same as a projection).
                        // After the extrapolation: the parents lie in half the ghost width, beyond the layers
                        // of the B.C. when it fills fewer, and must hold the value of this direction, not the
                        // one an earlier direction left at a re-entrant corner, which another rank computes
                        // under MPI.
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
