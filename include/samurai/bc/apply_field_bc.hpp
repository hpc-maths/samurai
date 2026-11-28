// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include "../boundary.hpp"
#include "../entry_table.hpp"
#include "../field/concepts.hpp"
#include "../static_dispatch.hpp"
#include "../stencil_table.hpp"
#include "polynomial_extrapolation.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>

#include <fmt/format.h>
#ifdef SAMURAI_WITH_MPI
#include <boost/mpi.hpp>
#endif
#include <stdexcept>

namespace samurai
{
    namespace detail
    {
        /**
         * The polynomial extrapolation fills the outer ghosts one layer at a time, with a
         * stencil that ends on the ghost to fill. That stencil grows with the layer until
         * it reaches the largest implemented size, then slides outward instead, resting on
         * the ghosts the shallower layers have already filled. It has to keep covering the
         * boundary cell, which caps the number of layers it can fill.
         */
        inline void check_ghost_width_for_polynomial_extrapolation(int ghost_width, std::size_t max_ghost_layers)
        {
            if (ghost_width > static_cast<int>(max_ghost_layers))
            {
                throw std::runtime_error(
                    fmt::format("The outer ghosts are filled by polynomial extrapolation, which reaches {} ghost layers at "
                                "most, but the mesh has a ghost width of {}.\n"
                                "To fix this issue, lower the ghost width (it is half of mesh_config.max_stencil_size()), or raise "
                                "max_stencil_size_implemented_PE in bc/polynomial_extrapolation.hpp and add the extrapolation "
                                "coefficients that go with it.",
                                max_ghost_layers,
                                ghost_width));
            }
        }
    }

    template <class Field, class Subset, std::size_t stencil_size, class Vector>
    void apply_bc_on_subset(Bc<Field>& bc,
                            Field& field,
                            Subset& subset,
                            const StencilAnalyzer<stencil_size, Field::dim>& stencil,
                            const Vector& direction)
    {
        auto bc_function = bc.get_apply_function(std::integral_constant<std::size_t, stencil_size>(), direction);
        if (bc.get_value_type() == BCVType::constant)
        {
            auto value = bc.constant_value();
            for_each_stencil(field.mesh(),
                             subset,
                             stencil,
                             [&, value](auto& cells)
                             {
                                 bc_function(field, cells, value);
                             });
        }
        else if (bc.get_value_type() == BCVType::function)
        {
            assert(stencil.has_origin);
            for_each_stencil(field.mesh(),
                             subset,
                             stencil,
                             [&](auto& cells)
                             {
                                 auto& cell_in    = cells[stencil.origin_index];
                                 auto face_coords = cell_in.face_center(direction);
                                 auto value       = bc.value(direction, cell_in, face_coords);
                                 bc_function(field, cells, value);
                             });
        }
        else
        {
            throw std::runtime_error("Unknown BC type");
        }
    }

    template <class Field, std::size_t stencil_size>
    void apply_bc_impl(Bc<Field>& bc, std::size_t level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        using mesh_id_t = typename Field::mesh_t::mesh_id_t;

        static constexpr std::size_t dim = Field::dim;

        auto& mesh = field.mesh();

        auto& region            = bc.get_region();
        auto& region_directions = region.first;
        auto& region_lca        = region.second;
        auto stencil_0          = bc.get_stencil(std::integral_constant<std::size_t, stencil_size>());

        for (std::size_t d = 0; d < region_directions.size(); ++d)
        {
            if (region_directions[d] != direction)
            {
                continue;
            }

            bool is_periodic = false;
            for (std::size_t i = 0; i < dim; ++i)
            {
                if (direction(i) != 0 && field.mesh().is_periodic(i))
                {
                    is_periodic = true;
                    break;
                }
            }
            if (!is_periodic)
            {
                bool is_cartesian_direction = is_cartesian(direction);

                if (is_cartesian_direction)
                {
                    auto stencil          = convert_for_direction(stencil_0, direction);
                    auto stencil_analyzer = make_stencil_analyzer(stencil);

                    // Inner cells in the boundary region
                    auto bdry_cells = intersection(mesh[mesh_id_t::cells][level], region_lca[d]).on(level);
                    if (level >= mesh.min_level()) // otherwise there is no cells
                    {
                        apply_bc_on_subset(bc, field, bdry_cells, stencil_analyzer, direction);
                    }
                }
            }
        }
    }

    template <class Field, std::size_t stencil_size>
    void apply_bc_impl(Bc<Field>& bc, std::size_t level, Field& field)
    {
        static_nested_loop<Field::dim, -1, 2>(
            [&](auto& direction)
            {
                if (xt::any(xt::not_equal(direction, 0))) // direction != {0, ..., 0}
                {
                    apply_bc_impl<Field, stencil_size>(bc, level, direction, field);
                }
            });
    }

    /**
     * Is the diagonal @a direction covered by a boundary region declaring @a region_directions?
     *
     * Either the diagonal itself is declared (the default @c Everywhere region enumerates every one
     * of the 3^dim - 1 directions), or every Cartesian component of it is declared - so a wall put
     * on {left, top, bottom} owns the top-left and bottom-left corners, which are corners *of that
     * wall*, but not the bottom-right one, where the neighbouring face carries another condition.
     * A corner between two different boundary conditions is deliberately left alone.
     */
    template <std::size_t dim, class Directions>
    bool diagonal_direction_is_declared(const Directions& region_directions, const DirectionVector<dim>& direction)
    {
        auto declared = [&](const DirectionVector<dim>& d)
        {
            return std::any_of(region_directions.begin(),
                               region_directions.end(),
                               [&](const auto& rd)
                               {
                                   return rd == d;
                               });
        };

        if (declared(direction))
        {
            return true;
        }

        for (std::size_t d = 0; d < dim; ++d)
        {
            if (direction[d] != 0)
            {
                DirectionVector<dim> component;
                component.fill(0);
                component[d] = direction[d];
                if (!declared(component))
                {
                    return false;
                }
            }
        }
        return true;
    }

    /**
     * Apply a boundary condition on the outer ghosts in a DIAGONAL (non-Cartesian) direction: the
     * domain corners in 2D, the domain edges and vertices in 3D.
     *
     * Only the boundary conditions that ask for it are applied here - see
     * @c Bc::fills_diagonal_directions(). No finite-volume condition does: an FV flux stencil never
     * reads a diagonal ghost, so those ghosts keep being filled by
     * @c update_outer_corners_by_polynomial_extrapolation, unchanged. A lattice-Boltzmann reflection
     * whose velocity set contains a diagonal velocity does: such a scheme streams across the corner,
     * so the corner ghost must carry the wall reflection and not an extrapolation of a distribution
     * function, which is meaningless there.
     *
     * The stencil needs no rotation. A reflection has @c stencil_size == 2, so the diagonal stencil is
     * just {inner, inner + direction}, exact for any direction - unlike @c convert_for_direction(),
     * which builds the rotation taking e1 to @a direction and hence only works for a Cartesian one.
     */
    template <class Field, std::size_t stencil_size>
    void apply_diagonal_bc_impl(Bc<Field>& bc, std::size_t level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        using mesh_id_t = typename Field::mesh_t::mesh_id_t;

        static constexpr std::size_t dim = Field::dim;

        if constexpr (dim == 1 || stencil_size != 2)
        {
            // 1D has no diagonal direction, and only the 2-point stencil of a reflection is
            // implemented: a wider diagonal stencil would need the general lattice-symmetry
            // machinery, which this does not add.
            return;
        }
        else
        {
            auto& mesh = field.mesh();

            if (level < mesh.min_level() || level > mesh.max_level())
            {
                return;
            }

            for (std::size_t d = 0; d < dim; ++d)
            {
                if (direction[d] != 0 && mesh.is_periodic(d))
                {
                    return; // a periodic axis has no real boundary in that direction
                }
            }

            if (!diagonal_direction_is_declared<dim>(bc.get_region().first, direction))
            {
                return;
            }

            Stencil<2, dim> stencil;
            xt::view(stencil, 0)  = 0;
            xt::view(stencil, 1)  = direction;
            auto stencil_analyzer = make_stencil_analyzer(stencil);

            // mesh.corner(direction) holds the inner corner cells of that diagonal, precomputed on
            // the mesh (the corner extrapolation uses it too). Restricted to the cells that exist at
            // this level: on an adapted mesh the corner is not covered at every level, and iterating
            // ghosts that do not exist is an out-of-bounds access.
            auto corner_cells = intersection(self(mesh.corner(direction)).on(level), mesh[mesh_id_t::cells][level]).on(level);

            apply_bc_on_subset(bc, field, corner_cells, stencil_analyzer, direction);
        }
    }

    /**
     * Apply, in the diagonal @a direction, those boundary conditions of @a field that fill diagonal
     * directions. A no-op for every finite-volume condition.
     */
    template <class Field>
        requires field_like<Field>
    void apply_field_bc_diagonal(std::size_t level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        static constexpr std::size_t max_stencil_size_implemented_BC = Bc<Field>::max_stencil_size_implemented;

        for (auto& bc : field.get_bc())
        {
            if (!bc->fills_diagonal_directions())
            {
                continue;
            }

            static_for<1, max_stencil_size_implemented_BC + 1>::apply(
                [&](auto integral_constant_i)
                {
                    static constexpr std::size_t i = decltype(integral_constant_i)::value;

                    if (bc->stencil_size() == i)
                    {
                        apply_diagonal_bc_impl<Field, i>(*bc.get(), level, direction, field);
                    }
                });
        }
    }

    template <class Mesh, std::size_t stencil_size, std::size_t... Is>
    auto stencil_origins_in_reference_impl(const Mesh& mesh,
                                           std::size_t level,
                                           const Stencil<stencil_size, Mesh::dim>& stencil,
                                           std::index_sequence<Is...>)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        // One copy of the reference cells per stencil cell, translated back by its offset.
        return intersection(translate(mesh[mesh_id_t::reference][level], DirectionVector<Mesh::dim>(-xt::view(stencil, Is)))...);
    }

    /**
     * The cells of @a level on which @a stencil can be laid: every cell it reaches, origin included, is in the reference mesh.
     *
     * Checking the outer ghosts alone is not enough. A coarse ghost that covers finer cells can be in the reference mesh
     * without its inner neighbour along the stencil. This happens at a re-entrant corner of a domain with a hole: the
     * ghost is only there to compute the details of the finer cells on the other side of the corner.
     */
    template <class Mesh, std::size_t stencil_size>
    auto stencil_origins_in_reference(const Mesh& mesh, std::size_t level, const Stencil<stencil_size, Mesh::dim>& stencil)
    {
        static_assert(stencil_size >= 2, "intersection requires at least two sets");

        return stencil_origins_in_reference_impl(mesh, level, stencil, std::make_index_sequence<stencil_size>{});
    }

    template <class Field>
        requires field_like<Field>
    void apply_field_bc(std::size_t level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        static constexpr std::size_t max_stencil_size_implemented_BC = Bc<Field>::max_stencil_size_implemented;

        for (auto& bc : field.get_bc())
        {
            // Dispatch on the runtime stencil size (in [1, max_stencil_size_implemented_BC]) to the
            // corresponding compile-time instantiation of apply_bc_impl.
            dispatch_static<1, max_stencil_size_implemented_BC>(static_cast<std::size_t>(bc->stencil_size()),
                                                                [&](auto integral_constant_i)
                                                                {
                                                                    static constexpr std::size_t i = decltype(integral_constant_i)::value;
                                                                    apply_bc_impl<Field, i>(*bc.get(), level, direction, field);
                                                                });
        }
    }

    template <class Field>
        requires field_like<Field>
    void apply_field_bc(Field& field, const DirectionVector<Field::dim>& direction)
    {
        using mesh_id_t = typename Field::mesh_t::mesh_id_t;
        auto& mesh      = field.mesh()[mesh_id_t::reference];

        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            apply_field_bc(level, direction, field);
        }
    }

    template <class Field>
        requires field_like<Field>
    void apply_field_bc(Field& field, std::size_t direction_index)
    {
        DirectionVector<Field::dim> direction;
        direction.fill(0);

        direction[direction_index] = 1;
        apply_field_bc(field, direction);

        direction[direction_index] = -1;
        apply_field_bc(field, direction);
    }

    template <class Field>
        requires field_like<Field>
    void apply_field_bc(std::size_t level, Field& field, std::size_t direction_index)
    {
        DirectionVector<Field::dim> direction;
        direction.fill(0);

        direction[direction_index] = 1;
        apply_field_bc(level, direction, field);

        direction[direction_index] = -1;
        apply_field_bc(level, direction, field);
    }

    template <class Field>
        requires field_like<Field>
    void apply_field_bc(Field& field)
    {
        for_each_cartesian_direction<Field::dim>(
            [&](const auto& direction)
            {
                apply_field_bc(field, direction);
            });
    }

    template <class Field, class... Fields>
        requires(field_like<Field> && (field_like<Fields> && ...))
    void apply_field_bc(Field& field, Fields&... other_fields)
    {
        apply_field_bc(field, other_fields...);
    }

    namespace detail
    {
        /**
         * For each ghost layer from @a first_layer to @a last_layer, calls f(stencil_size, layer), where stencil_size is a
         * std::integral_constant: the size of the line stencil that ends on the ghost of that layer.
         */
        template <class Func>
        void for_each_extrapolated_ghost_layer(int first_layer, int last_layer, Func&& f)
        {
            // PolynomialExtrapolation is only implemented for even stencil_size, so we dispatch directly on the
            // ghost layer instead of on the stencil size, to avoid instantiating the unused odd-stencil_size
            // candidates.
            for (int ghost_layer = first_layer; ghost_layer <= last_layer; ++ghost_layer)
            {
                dispatch_static<1, max_ghost_layers_implemented_PE>(
                    static_cast<std::size_t>(ghost_layer),
                    [&](auto ghost_layer_)
                    {
                        static constexpr std::size_t layer = decltype(ghost_layer_)::value;
                        // The stencil ends on the ghost of that layer. It grows with the layer until it
                        // reaches the largest implemented size, then slides outward at constant size.
                        static constexpr std::size_t stencil_size = std::min(2 * layer, max_stencil_size_implemented_PE);

                        f(std::integral_constant<std::size_t, stencil_size>{}, layer);
                    });
            }
        }

        // The line stencil of `stencil_size` cells along `direction` that ends on the ghost of the layer `layer`.
        template <std::size_t stencil_size, std::size_t dim>
        auto extrapolation_stencil(std::size_t layer, const DirectionVector<dim>& direction)
        {
            const int stencil_start = static_cast<int>(layer) - static_cast<int>(stencil_size) + 1;
            return convert_for_direction(line_stencil_from<dim, 0, stencil_size>(stencil_start), direction);
        }

        // The boundary cells of `level` in `direction` on which the extrapolation stencil of the ghost layer
        // `layer` is laid: past the first layer, the ghost a stencil ends on has to exist, which is not always
        // the case for large stencils.
        template <std::size_t dim, std::size_t stencil_size>
        auto extrapolated_ghosts_at_first_layer_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir)
                {
                    using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    return intersection(mesh[mesh_id_t::cells][level], domain_boundary(mesh, level, dir)).on(level);
                },
                [](std::size_t, const DirectionVector<dim>& dir)
                {
                    return extrapolation_stencil<stencil_size>(1, dir);
                });
        }

        template <std::size_t dim, std::size_t stencil_size>
        auto extrapolated_ghosts_at_cells_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    auto translated_outer_nghbr = translate(mesh[mesh_id_t::reference][level], -static_cast<int>(ghost_layer) * dir);
                    return intersection(translated_outer_nghbr, mesh[mesh_id_t::cells][level], domain_boundary(mesh, level, dir)).on(level);
                },
                [](std::size_t, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    return extrapolation_stencil<stencil_size>(ghost_layer, dir);
                });
        }

        // The ghosts of the boundary of `level` in `direction` whose outer neighbours are extrapolated:
        // the inner ghosts of the union that are not cells, with their whole stencil in the reference mesh.
        template <std::size_t dim, std::size_t stencil_size>
        auto extrapolated_ghosts_at_inner_ghosts_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    using mesh_id_t       = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    const auto stencil    = extrapolation_stencil<stencil_size>(ghost_layer, dir);
                    const auto& domain    = mesh.domain(level);
                    auto boundary_ghosts  = difference(domain, translate(domain, -dir));
                    auto stencil_origins  = stencil_origins_in_reference(mesh, level, stencil);
                    auto potential_inner  = intersection(stencil_origins, boundary_ghosts).on(level);
                    auto inner_cells_and_ghosts = intersection(potential_inner, mesh.get_union()[level]).on(level);
                    // the translations keep their offsets by value: nothing refers to the local stencil
                    return difference(inner_cells_and_ghosts, mesh[mesh_id_t::cells][level]).on(level);
                },
                [](std::size_t, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    return extrapolation_stencil<stencil_size>(ghost_layer, dir);
                });
        }

        // The corner cells of `level` in the diagonal `direction` on which the extrapolation stencil of the
        // diagonal ghost of the layer `layer` is laid.
        template <std::size_t dim, std::size_t stencil_size>
        auto corner_first_layer_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir)
                {
                    using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    return intersection(mesh[mesh_id_t::cells][level], self(mesh.corner(dir)).on(level)).on(level);
                },
                [](std::size_t, const DirectionVector<dim>& dir)
                {
                    return extrapolation_stencil<stencil_size>(1, dir);
                });
        }

        template <std::size_t dim, std::size_t stencil_size>
        auto corner_diagonal_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    auto corner     = self(mesh.corner(dir)).on(level);
                    auto translated_outer_nghbr = translate(mesh[mesh_id_t::reference][level], -static_cast<int>(ghost_layer) * dir);
                    return intersection(translated_outer_nghbr, mesh[mesh_id_t::cells][level], corner).on(level);
                },
                [](std::size_t, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    return extrapolation_stencil<stencil_size>(ghost_layer, dir);
                });
        }

        // Past the largest implemented stencil size, the diagonal ghost of the layer `layer` is a copy of
        // the inner cell mirrored across the corner: the cell, then the ghost.
        template <std::size_t dim>
        auto corner_mirror_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    using mesh_id_t     = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    const auto to_ghost = (2 * static_cast<int>(ghost_layer) - 1) * dir;
                    const auto to_inner = (1 - static_cast<int>(ghost_layer)) * dir;
                    auto corner         = self(mesh.corner(dir)).on(level);
                    return intersection(translate(corner, DirectionVector<dim>(to_inner)),
                                        mesh[mesh_id_t::cells][level],
                                        translate(mesh[mesh_id_t::reference][level], DirectionVector<dim>(-to_ghost)))
                        .on(level);
                },
                [](std::size_t, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    Stencil<2, dim> stencil;
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        stencil(0, d) = 0;
                        stencil(1, d) = (2 * static_cast<int>(ghost_layer) - 1) * dir[d];
                    }
                    return stencil;
                });
        }

        // Calls f(k, delta) for each off-diagonal ghost of a corner block: the ghost is at the offset delta
        // from the diagonal ghost of the layer k, the one at k * direction from the corner cell.
        //
        // With n non-zero components in the direction, delta = sum_{p=1}^{n-1} (g_p - (k - 1)) * e_p, where
        // g_p is in {0, ..., ghost_width - 1}, e_p is the direction restricted to its p-th non-zero
        // component, and not all g_p equal k - 1 (that is the diagonal ghost itself).
        //
        // Example (direction=(-1,-1,-1), ghost_width=2):
        //   k=1: source=(-1,-1,-1). Fill: (-1,-2,-1), (-1,-1,-2), (-1,-2,-2).
        //   k=2: source=(-2,-2,-2). Fill: (-2,-1,-1), (-2,-1,-2), (-2,-2,-1).
        template <std::size_t dim, class Func>
        void for_each_off_diagonal_offset(const DirectionVector<dim>& direction, int ghost_width, Func&& f)
        {
            std::size_t num_nonzero = 0;
            std::array<DirectionVector<dim>, dim> e_dirs;
            for (std::size_t d = 0; d < dim; ++d)
            {
                if (direction[d] != 0)
                {
                    e_dirs[num_nonzero].fill(0);
                    e_dirs[num_nonzero][d] = direction[d];
                    ++num_nonzero;
                }
            }
            if (num_nonzero < 2)
            {
                return; // No off-diagonal ghosts for Cartesian directions
            }
            std::size_t num_combos = 1;
            for (std::size_t p = 1; p < num_nonzero; ++p)
            {
                num_combos *= static_cast<std::size_t>(ghost_width);
            }
            for (int k = 1; k <= ghost_width; ++k)
            {
                for (std::size_t combo = 0; combo < num_combos; ++combo)
                {
                    DirectionVector<dim> delta;
                    delta.fill(0);
                    bool is_source  = true;
                    std::size_t tmp = combo;
                    for (std::size_t p = 1; p < num_nonzero; ++p)
                    {
                        const int d_p = static_cast<int>(tmp % static_cast<std::size_t>(ghost_width)) - (k - 1);
                        tmp /= static_cast<std::size_t>(ghost_width);
                        delta += d_p * e_dirs[p];
                        is_source = is_source && d_p == 0;
                    }
                    if (!is_source)
                    {
                        f(k, delta);
                    }
                }
            }
        }

        // The off-diagonal ghosts of the corner of the diagonal `direction`, at `level`: each is a copy of the
        // diagonal ghost of its layer, once corner_diagonal_ghosts are filled.
        //
        // Only where the corner holds cells at this level: on an adapted mesh, the corner is not necessarily
        // covered by cells at every level, and then neither the diagonal ghosts nor the ghosts to fill need
        // exist. The corner ghosts of such a level are filled from the finer levels (see project_corner_below).
        // The corner cells of `level` in the diagonal `direction`, each with, for every ghost layer k, the
        // diagonal ghost at k * direction followed by the off-diagonal ghosts of that layer, its copies:
        // ghost_width groups of N / ghost_width cells (see for_each_off_diagonal_offset).
        template <std::size_t dim, std::size_t N>
        auto corner_off_diagonal_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir, int)
                {
                    using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    return intersection(self(mesh.corner(dir)).on(level), mesh[mesh_id_t::cells][level]).on(level);
                },
                [](std::size_t, const DirectionVector<dim>& dir, int ghost_width)
                {
                    Stencil<N, dim> stencil;
                    std::size_t c = 0;
                    int layer     = 0;
                    for_each_off_diagonal_offset<dim>(dir,
                                                      ghost_width,
                                                      [&](int k, const auto& delta)
                                                      {
                                                          if (k != layer)
                                                          {
                                                              for (std::size_t d = 0; d < dim; ++d)
                                                              {
                                                                  stencil(c, d) = k * dir[d];
                                                              }
                                                              ++c;
                                                              layer = k;
                                                          }
                                                          for (std::size_t d = 0; d < dim; ++d)
                                                          {
                                                              stencil(c, d) = k * dir[d] + delta[d];
                                                          }
                                                          ++c;
                                                      });
                    assert(c == N && "the off-diagonal stencil has ghost_width^n cells");
                    return stencil;
                });
        }

        // The level and the coordinates of the cell stored at `storage_index`, for an error message.
        template <class Mesh>
        std::string describe_cell(const Mesh& mesh, std::size_t storage_index)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            std::ostringstream where;
            where << "storage index " << storage_index;
            for_each_interval(mesh[mesh_id_t::reference],
                              [&](std::size_t level, const auto& i, const auto& index)
                              {
                                  const auto first = static_cast<std::size_t>(i.index + i.start);
                                  if (storage_index >= first && storage_index < first + i.size())
                                  {
                                      where << " (level " << level
                                            << ", i = " << i.start + static_cast<decltype(i.start)>(storage_index - first)
                                            << ", index = " << index << ")";
                                  }
                              });
            return where.str();
        }

        // Stops on a NaN read in `source` to fill `ghost`, under SAMURAI_CHECK_NAN.
        // `what` names the step, for the message: "projection of the B.C.", ...
        template <class Field>
        void stop_on_nan([[maybe_unused]] const Field& field,
                         [[maybe_unused]] CellRef source,
                         [[maybe_unused]] CellRef ghost,
                         [[maybe_unused]] const char* what)
        {
#ifdef SAMURAI_CHECK_NAN
            bool nan = false;
            if constexpr (Field::is_scalar)
            {
                nan = std::isnan(field[source]);
            }
            else
            {
                const auto value = field[source];
                for (std::size_t c = 0; c < Field::n_comp; ++c)
                {
                    nan = nan || std::isnan(value[c]);
                }
            }
            if (nan)
            {
#ifdef SAMURAI_WITH_MPI
                boost::mpi::communicator world;
                std::cerr << "[" << world.rank() << "] ";
#endif
                std::cerr << "NaN found in the cell of " << describe_cell(field.mesh(), source.index) << " during the " << what
                          << " into the ghost of " << describe_cell(field.mesh(), ghost.index) << std::endl;
                std::exit(1);
            }
#endif
        }

        // Same arithmetic as PolynomialExtrapolation, component by component: the last cell of the stencil
        // from the others. With two cells, a copy.
        template <class Field, std::size_t stencil_size>
        SAMURAI_INLINE void extrapolate_cells(Field& field, const StencilEntry<stencil_size, Field::dim>& s)
        {
            field[s[stencil_size - 1]] = extrapolated_value<stencil_size>(
                [&](std::size_t k)
                {
                    return field[s[k]];
                });
        }

        // The kernel that extrapolates the entries of a table into `field`, and
        // stops on a NaN in the cells it reads, under SAMURAI_CHECK_NAN.
        template <class Field>
        auto extrapolation_of(Field& field)
        {
            return [&field](const auto& s)
            {
                constexpr std::size_t stencil_size = std::tuple_size_v<decltype(s.indices)>;
                for (std::size_t k = 0; k + 1 < stencil_size; ++k)
                {
                    stop_on_nan(field, s[k], s[stencil_size - 1], "polynomial extrapolation");
                }
                extrapolate_cells(field, s);
            };
        }
    }

    // Fills the corner ghosts of `level` in the diagonal `direction`: the diagonal ones layer by layer, by
    // polynomial extrapolation, then the others, copies of the diagonal ghost of their layer.
    template <class Field>
    void update_outer_corners_by_polynomial_extrapolation(std::size_t level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        static constexpr std::size_t dim = Field::dim;

        if constexpr (dim > 1)
        {
            const auto& mesh      = field.mesh();
            const DirectionVector<dim> dir(direction);
            const int ghost_width = mesh.ghost_width();

            const auto extrapolate = detail::extrapolation_of(field);

            for (int ghost_layer = 1; ghost_layer <= ghost_width; ++ghost_layer)
            {
                const auto layer = static_cast<std::size_t>(ghost_layer);
                if (2 * layer <= detail::max_stencil_size_implemented_PE)
                {
                    // PolynomialExtrapolation is only implemented for even stencil_size, so we dispatch directly
                    // on the ghost layer (stencil_size = 2 * ghost_layer).
                    dispatch_static<1, detail::max_stencil_size_implemented_PE / 2>(
                        layer,
                        [&](auto ghost_layer_)
                        {
                            static constexpr std::size_t stencil_size = 2 * decltype(ghost_layer_)::value;
                            if (layer == 1)
                            {
                                for_each_entry(mesh, detail::corner_first_layer_table<dim, stencil_size>()(level, dir), extrapolate);
                            }
                            else
                            {
                                for_each_entry(mesh, detail::corner_diagonal_table<dim, stencil_size>()(level, dir, layer), extrapolate);
                            }
                        });
                }
                else
                {
                    for_each_entry(mesh, detail::corner_mirror_table<dim>()(level, dir, layer), extrapolate);
                }
            }
            // the off-diagonal ghosts, copies of the diagonal ghost of their layer
            std::size_t n_nonzero = 0;
            for (std::size_t d = 0; d < dim; ++d)
            {
                n_nonzero += dir[d] != 0 ? 1 : 0;
            }
            if (ghost_width > 1)
            {
                dispatch_static<2, detail::max_ghost_layers_implemented_PE>(
                    static_cast<std::size_t>(ghost_width),
                    [&](auto ghost_width_)
                    {
                        static constexpr std::size_t gw = decltype(ghost_width_)::value;
                        auto copy_layers                = [&](auto n_cells_)
                        {
                            static constexpr std::size_t n_cells = decltype(n_cells_)::value;
                            static constexpr std::size_t group   = n_cells / gw;
                            for_each_entry(mesh,
                                           detail::corner_off_diagonal_table<dim, n_cells>()(level, dir, ghost_width),
                                           [&](const auto& s)
                                           {
                                               for (std::size_t first = 0; first < n_cells; first += group)
                                               {
                                                   for (std::size_t j = first + 1; j < first + group; ++j)
                                                   {
                                                       detail::stop_on_nan(field, s[first], s[j], "polynomial extrapolation");
                                                       field[s[j]] = field[s[first]];
                                                   }
                                               }
                                           });
                        };
                        if (n_nonzero == 2)
                        {
                            copy_layers(std::integral_constant<std::size_t, gw * gw>{});
                        }
                        else if constexpr (dim == 3)
                        {
                            copy_layers(std::integral_constant<std::size_t, gw * gw * gw>{});
                        }
                    });
            }
        }
    }

    template <class Field>
    void update_outer_corners_by_polynomial_extrapolation(std::size_t level, Field& field)
    {
        static constexpr std::size_t dim = Field::dim;

        if constexpr (dim == 1)
        {
            return; // No outer corners in 1D
        }

        for_each_diagonal_direction<dim>(
            [&](const auto& direction)
            {
                bool is_periodic = false;
                for (std::size_t i = 0; i < dim; ++i)
                {
                    if (direction(i) != 0 && field.mesh().is_periodic(i))
                    {
                        is_periodic = true;
                        break;
                    }
                }
                if (!is_periodic)
                {
                    update_outer_corners_by_polynomial_extrapolation(level, direction, field);
                }
            });
    }

    template <class Field>
    void update_further_ghosts_by_polynomial_extrapolation(std::size_t level, const DirectionVector<Field::dim>& direction, Field& field)
    {
        static constexpr std::size_t dim = Field::dim;

        const auto& mesh      = field.mesh();
        const int ghost_width = mesh.ghost_width();
        const DirectionVector<dim> dir(direction);

        detail::check_ghost_width_for_polynomial_extrapolation(ghost_width, detail::max_ghost_layers_implemented_PE);

        const auto extrapolate = detail::extrapolation_of(field);

        // 1. We fill the ghosts that are further than those filled by the B.C. (where there are boundary cells)

        int ghost_layers_filled_by_bc = 0;
        for (auto& bc : field.get_bc())
        {
            ghost_layers_filled_by_bc = std::max(ghost_layers_filled_by_bc, bc->stencil_size() / 2);
        }

        detail::for_each_extrapolated_ghost_layer(
            ghost_layers_filled_by_bc + 1,
            ghost_width,
            [&](auto stencil_size_, std::size_t layer)
            {
                static constexpr std::size_t stencil_size = decltype(stencil_size_)::value;
                if (layer == 1)
                {
                    for_each_entry(mesh, detail::extrapolated_ghosts_at_first_layer_table<dim, stencil_size>()(level, dir), extrapolate);
                }
                else
                {
                    for_each_entry(mesh, detail::extrapolated_ghosts_at_cells_table<dim, stencil_size>()(level, dir, layer), extrapolate);
                }
            });

        // 2. We fill the ghosts that are further than those filled by the projection of the B.C. (where there are ghost cells below
        // boundary cells)

        const int ghost_layers_filled_by_projection_bc = 1;

        detail::for_each_extrapolated_ghost_layer(ghost_layers_filled_by_projection_bc + 1,
                                                  ghost_width,
                                                  [&](auto stencil_size_, std::size_t layer)
                                                  {
                                                      static constexpr std::size_t stencil_size = decltype(stencil_size_)::value;
                                                      for_each_entry(mesh,
                                                                     detail::extrapolated_ghosts_at_inner_ghosts_table<dim, stencil_size>()(level, dir, layer),
                                                                     extrapolate);
                                                  });
    }

    template <class Field>
    void update_further_ghosts_by_polynomial_extrapolation(Field& field, const DirectionVector<Field::dim>& direction)
    {
        using mesh_id_t = typename Field::mesh_t::mesh_id_t;
        auto& mesh      = field.mesh()[mesh_id_t::reference];

        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            update_further_ghosts_by_polynomial_extrapolation(level, direction, field);
        }
    }

    template <class Field>
    void update_further_ghosts_by_polynomial_extrapolation(Field& field)
    {
        for_each_cartesian_direction<Field::dim>(
            [&](const auto& direction)
            {
                update_further_ghosts_by_polynomial_extrapolation(field, direction);
            });
    }

    template <class Field, class... Fields>
    void update_further_ghosts_by_polynomial_extrapolation(Field& field, Fields&... other_fields)
    {
        update_further_ghosts_by_polynomial_extrapolation(field);
        update_further_ghosts_by_polynomial_extrapolation(other_fields...);
    }
}
