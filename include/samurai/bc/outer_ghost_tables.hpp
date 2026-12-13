// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

// The entry tables of the ghosts outside the domain and the kernels that fill
// them: the projection and the prediction of the B.C. ghosts, the polynomial
// extrapolation of the further layers, and the corner ghosts. The functions
// that run them are in apply_field_bc.hpp and algorithm/update_outer_ghost.hpp.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../algorithm.hpp"
#include "../boundary.hpp"
#include "../static_dispatch.hpp"
#include "../stencil.hpp"
#include "../subset/node.hpp"
#include "../tables.hpp"
#include "../tables/entry_table.hpp"
#include "polynomial_extrapolation_formula.hpp"

#if defined(SAMURAI_CHECK_NAN) && !defined(NDEBUG)
#include "../io/hdf5.hpp"
#endif
#ifdef SAMURAI_WITH_MPI
#include <boost/mpi.hpp>
#endif

namespace samurai
{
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

    namespace detail
    {
        //////////////////////////////////////////////////////////////////////
        // Kernels
        //////////////////////////////////////////////////////////////////////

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
                for (std::size_t c = 0; c < Field::n_comp; ++c)
                {
                    nan = nan || std::isnan(field[source][c]);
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
#ifndef NDEBUG
                save(fs::current_path(), "update_ghosts", {true, true}, field.mesh(), field);
#endif
                std::exit(1);
            }
#endif
        }

        // The second cell of a two-cell entry gets the value of the first.
        template <class Field>
        SAMURAI_INLINE void copy_entry(Field& field, const StencilEntry<2, Field::dim>& s)
        {
            field[s[1]] = field[s[0]];
        }

        // The cell of `e` gets the mean of its children, 0 without any.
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

        // Same arithmetic as PolynomialExtrapolation, component by component: the last cell of the stencil
        // from the others.
        template <class Field, std::size_t stencil_size>
        SAMURAI_INLINE void extrapolate_cells(Field& field, const StencilEntry<stencil_size, Field::dim>& s)
        {
            if constexpr (Field::is_scalar)
            {
                field[s[stencil_size - 1]] = extrapolated_value<stencil_size>(
                    [&](std::size_t k)
                    {
                        return field[s[k]];
                    });
            }
            else
            {
                // one component at a time, as the scalar expression: the compiler contracts it into
                // fused multiply-adds the same way, so a vector field rounds as the scalar code does
                for (std::size_t c = 0; c < Field::n_comp; ++c)
                {
                    field[s[stencil_size - 1]][c] = extrapolated_value<stencil_size>(
                        [&](std::size_t k)
                        {
                            return field[s[k]][c];
                        });
                }
            }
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

        /**
         * The cells of @a level whose cell at @a offset is a ghost outside the domain, in the reference mesh: the
         * ghosts outside the domain, pulled back by @a offset.
         *
         * The ghosts of a boundary cell are its outer ghosts only when the domain is at least as thick as the ghost
         * width around them. Across a slit, or a gap between two parts of the domain along a diagonal, the cell at
         * @a offset can be a cell of the domain on the other side, which this leaves out. This is the convention of
         * domain_boundary_outer_layer: boundary cells pushed out by the offset, minus the whole domain.
         */
        template <class Mesh>
        auto cells_facing_an_outer_ghost(const Mesh& mesh, std::size_t level, const DirectionVector<Mesh::dim>& offset)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            return translate(difference(mesh[mesh_id_t::reference][level], mesh.domain(level)), DirectionVector<Mesh::dim>(-offset));
        }

        //////////////////////////////////////////////////////////////////////
        // Projection and prediction of the B.C. ghosts
        //////////////////////////////////////////////////////////////////////

        // The cells of `ghosts` that are not within `n_layers` cells of the
        // boundary of `level` in any direction, as a level cell array. On a
        // domain with a hole, the B.C. of each direction also fills these
        // ghosts in the other directions (see cross_direction_bc_layers).
        template <class Mesh, class Set>
        auto without_cross_direction_bc_ghosts(const Mesh& mesh, std::size_t level, std::size_t n_layers, const Set& ghosts)
        {
            using lca_t = typename Mesh::lca_type;
            if (n_layers == 0)
            {
                return lca_t(ghosts);
            }
            return lca_t(difference(ghosts, domain_boundary_outer_layer(mesh, level, static_cast<int>(n_layers))));
        }

        // The ghosts of `level` in the layer `layer` outside the domain in
        // `direction`, facing the union, without those within
        // `n_excluded_layers` of the boundary in any direction: those
        // project_bc fills with the mean of their children, found at
        // level + 1 or, when they have none there, at level + 2.
        template <std::size_t dim>
        auto bc_projection_table()
        {
            return children_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& direction, std::size_t layer, std::size_t n_excluded_layers)
                {
                    using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    // the boundary cells of the union pushed out by `layer`, minus the domain: across a part of the
                    // domain thinner than `layer`, they reach cells of the domain
                    auto boundary_cells = intersection(mesh.get_union()[level], mesh.domain_face(level, direction));
                    auto outside_layer  = difference(translate(boundary_cells, static_cast<int>(layer) * direction), mesh.domain(level));
                    return without_cross_direction_bc_ghosts(mesh,
                                                             level,
                                                             n_excluded_layers,
                                                             intersection(outside_layer, mesh[mesh_id_t::reference][level]).on(level));
                },
                2);
        }

        // The ghosts of `level` below the `n_layers` layers of B.C. ghosts at
        // level - 1 outside the domain in `direction`, without those within
        // `n_excluded_layers` of the boundary in any direction, each after
        // its parent: those predict_bc copies from their parent.
        template <std::size_t dim>
        auto bc_prediction_table()
        {
            return stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& direction, std::size_t n_layers, std::size_t n_excluded_layers)
                {
                    using mesh_id_t      = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    const auto bc_ghosts = domain_boundary_outer_layer(mesh, level - 1, direction, static_cast<int>(n_layers));
                    return without_cross_direction_bc_ghosts(mesh,
                                                             level,
                                                             n_excluded_layers,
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

        //////////////////////////////////////////////////////////////////////
        // Polynomial extrapolation of the further layers
        //////////////////////////////////////////////////////////////////////

        /**
         * For each ghost layer from @a first_layer to @a last_layer, calls f(stencil_size, layer), where stencil_size is a
         * std::integral_constant: the size of the line stencil that ends on the ghost of that layer.
         */
        template <class Func>
        void for_each_extrapolated_ghost_layer(std::size_t first_layer, std::size_t last_layer, Func&& f)
        {
            // PolynomialExtrapolation is only implemented for even stencil_size, so we dispatch directly on the
            // ghost layer instead of on the stencil size, to avoid instantiating the unused odd-stencil_size
            // candidates.
            for (std::size_t ghost_layer = first_layer; ghost_layer <= last_layer; ++ghost_layer)
            {
                dispatch_static<1, max_ghost_layers_implemented_PE>(
                    ghost_layer,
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

        // The table of the extrapolation stencil of `stencil_size` cells that ends on the ghost of the layer
        // `ghost_layer` in `dir`, laid on the cells set_fn(mesh, level, dir, ghost_layer) gives.
        template <std::size_t dim, std::size_t stencil_size, class SetFn>
        auto extrapolation_table(SetFn set_fn)
        {
            return stencil_table(set_fn,
                                 [](std::size_t, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                                 {
                                     return extrapolation_stencil<stencil_size>(ghost_layer, dir);
                                 });
        }

        // The cells of `region` at `level` whose ghost of the layer `ghost_layer` in `dir` is a ghost outside the
        // domain in the reference mesh: past the first layer, that ghost does not always exist, and across a part of
        // the domain thinner than the ghost width it is a cell of the domain.
        template <class Mesh, std::size_t dim, class Region>
        auto
        cells_with_outer_ghost(const Mesh& mesh, std::size_t level, const DirectionVector<dim>& dir, std::size_t ghost_layer, const Region& region)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            return intersection(cells_facing_an_outer_ghost(mesh, level, static_cast<int>(ghost_layer) * dir),
                                mesh[mesh_id_t::cells][level],
                                region)
                .on(level);
        }

        // The boundary cells of `level` in `direction` on which the extrapolation stencil of the ghost layer
        // `ghost_layer` is laid.
        template <std::size_t dim, std::size_t stencil_size>
        auto boundary_cell_extrapolation_table()
        {
            return extrapolation_table<dim, stencil_size>(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    return cells_with_outer_ghost(mesh, level, dir, ghost_layer, domain_boundary(mesh, level, dir));
                });
        }

        // The inner ghosts of the boundary of `level` in `direction` on which the extrapolation stencil of the
        // ghost layer `ghost_layer` is laid: the ghosts of the union in the last layer of the domain, with
        // their whole stencil in the reference mesh and the ghost it ends on outside the domain.
        template <std::size_t dim, std::size_t stencil_size>
        auto inner_ghost_extrapolation_table()
        {
            return extrapolation_table<dim, stencil_size>(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    using mesh_id_t        = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    const auto stencil     = extrapolation_stencil<stencil_size>(ghost_layer, dir);
                    const auto& domain     = mesh.domain(level);
                    auto last_domain_layer = difference(domain, translate(domain, -dir));
                    // the translations keep their offsets by value: nothing refers to the local stencil
                    auto origins = intersection(stencil_origins_in_reference(mesh, level, stencil),
                                                cells_facing_an_outer_ghost(mesh, level, static_cast<int>(ghost_layer) * dir),
                                                last_domain_layer,
                                                mesh.get_union()[level])
                                       .on(level);
                    return difference(origins, mesh[mesh_id_t::cells][level]).on(level);
                });
        }

        //////////////////////////////////////////////////////////////////////
        // Corner ghosts
        //////////////////////////////////////////////////////////////////////

        // The corner cells of `level` in the diagonal `direction` on which the extrapolation stencil of the
        // diagonal ghost of the layer `ghost_layer` is laid.
        template <std::size_t dim, std::size_t stencil_size>
        auto corner_extrapolation_table()
        {
            return extrapolation_table<dim, stencil_size>(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir, std::size_t ghost_layer)
                {
                    return cells_with_outer_ghost(mesh, level, dir, ghost_layer, self(mesh.corner(dir)).on(level));
                });
        }

        // Past the largest implemented stencil size, the diagonal ghost of the layer `ghost_layer` is a copy of
        // the inner cell mirrored across the corner, when it is outside the domain: the cell, then the ghost.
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
                                        cells_facing_an_outer_ghost(mesh, level, DirectionVector<dim>(to_ghost)))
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

        // Calls f(delta) for each off-diagonal ghost of the layer `layer` of a corner: the ghost is at the
        // offset delta from the diagonal ghost of that layer, the one at layer * direction from the corner cell.
        //
        // With n non-zero components in the direction, delta = sum_{p=1}^{n-1} (g_p - (layer - 1)) * e_p, where
        // g_p is in {0, ..., ghost_width - 1}, e_p is the direction restricted to its p-th non-zero
        // component, and not all g_p equal layer - 1 (that is the diagonal ghost itself).
        //
        // Example (direction=(-1,-1,-1), ghost_width=2), from the corner cell:
        //   layer 1: diagonal ghost (-1,-1,-1). Off-diagonal ghosts: (-1,-2,-1), (-1,-1,-2), (-1,-2,-2).
        //   layer 2: diagonal ghost (-2,-2,-2). Off-diagonal ghosts: (-2,-1,-1), (-2,-1,-2), (-2,-2,-1).
        template <std::size_t dim, class Func>
        void for_each_off_diagonal_offset(const DirectionVector<dim>& direction, std::size_t ghost_width, std::size_t layer, Func&& f)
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
                num_combos *= ghost_width;
            }
            for (std::size_t combo = 0; combo < num_combos; ++combo)
            {
                DirectionVector<dim> delta;
                delta.fill(0);
                bool is_diagonal = true;
                std::size_t tmp  = combo;
                for (std::size_t p = 1; p < num_nonzero; ++p)
                {
                    const int d_p = static_cast<int>(tmp % ghost_width) - static_cast<int>(layer - 1);
                    tmp /= ghost_width;
                    delta += d_p * e_dirs[p];
                    is_diagonal = is_diagonal && d_p == 0;
                }
                if (!is_diagonal)
                {
                    f(delta);
                }
            }
        }

        // One layer of a corner cell: the diagonal ghost of the layer, the
        // source, and the off-diagonal ghosts of that layer, its copies.
        struct CornerCopy
        {
            std::size_t source;
            PoolRange targets;
        };

        // A family of tables written for the corners: for each corner cell of the
        // set, one CornerCopy per ghost layer. The number of copies depends on the
        // ghost width and on the direction, hence a pool instead of a stencil.
        //
        // Only the ghosts outside the domain are listed: across a gap between two
        // parts of the domain thinner than the ghost width, the diagonal ghost or
        // an off-diagonal one of a layer is a cell of the other part. A layer
        // whose diagonal ghost is in the domain has no source, and is left out.
        template <std::size_t dim>
        struct CornerCopiesFamily
        {
            template <class...>
            using row_type = CornerCopy;

            std::size_t ghost_width;

            template <class Mesh, class Set, class Emit>
            void record(const Mesh& mesh, Set& set, Emit& emit, std::size_t level, const DirectionVector<dim>& dir) const
            {
                using value_t      = typename Mesh::interval_t::value_t;
                using coord_t      = typename Mesh::interval_t::coord_index_t;
                const auto& domain = mesh.domain(level);
                for_each_table_interval(mesh,
                                        set,
                                        [&](const auto& mesh_interval)
                                        {
                                            const auto& index = mesh_interval.index;
                                            for (auto x = mesh_interval.i.start; x < mesh_interval.i.end; ++x)
                                            {
                                                // the storage index of the cell at `offset` from the corner cell x
                                                auto at = [&](const DirectionVector<dim>& offset)
                                                {
                                                    xt::xtensor_fixed<value_t, xt::xshape<dim - 1>> above;
                                                    for (std::size_t d = 1; d < dim; ++d)
                                                    {
                                                        above[d - 1] = static_cast<value_t>(index[d - 1] + offset[d]);
                                                    }
                                                    return memory_offset(mesh, {level, static_cast<value_t>(x + offset[0]), above});
                                                };
                                                // is the cell at `offset` from the corner cell x outside the domain?
                                                auto outside = [&](const DirectionVector<dim>& offset)
                                                {
                                                    xt::xtensor_fixed<coord_t, xt::xshape<dim>> coords;
                                                    coords[0] = static_cast<coord_t>(x + offset[0]);
                                                    for (std::size_t d = 1; d < dim; ++d)
                                                    {
                                                        coords[d] = static_cast<coord_t>(index[d - 1] + offset[d]);
                                                    }
                                                    return find(domain, coords) < 0;
                                                };
                                                for (std::size_t layer = 1; layer <= ghost_width; ++layer)
                                                {
                                                    const DirectionVector<dim> diagonal_ghost(static_cast<int>(layer) * dir);
                                                    if (!outside(diagonal_ghost))
                                                    {
                                                        continue;
                                                    }
                                                    CornerCopy copy{at(diagonal_ghost), emit.new_range()};
                                                    for_each_off_diagonal_offset<dim>(
                                                        dir,
                                                        ghost_width,
                                                        layer,
                                                        [&](const DirectionVector<dim>& delta)
                                                        {
                                                            const DirectionVector<dim> ghost(diagonal_ghost + delta);
                                                            if (outside(ghost))
                                                            {
                                                                emit.add(copy.targets, at(ghost));
                                                            }
                                                        });
                                                    emit(copy);
                                                }
                                            }
                                        });
            }

            template <class... Params>
            auto visitor(const Params&...) const
            {
                return [](const CornerCopy& copy, std::span<const std::size_t> pool, auto&& kernel)
                {
                    kernel(CellRef{copy.source}, CellRange(cells_of(pool, copy.targets)));
                };
            }
        };

        // The corner cells of `level` in the diagonal `direction`, with their off-diagonal copies, layer by
        // layer. On an adapted mesh, the corner is not necessarily covered by cells at every level: only the
        // corner cells of this level are listed, and the corner ghosts of the other levels are filled from
        // the finer levels (see corner_below_table).
        template <std::size_t dim>
        auto corner_copies_table(std::size_t ghost_width)
        {
            return table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir)
                {
                    using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    return intersection(self(mesh.corner(dir)).on(level), mesh[mesh_id_t::cells][level]).on(level);
                },
                CornerCopiesFamily<dim>{ghost_width});
        }

        // The corner ghosts at level - delta below the outer corner ghosts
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
                    // the corner pushed out by `dir`, minus the domain, at both levels: across a gap between two
                    // parts of the domain along the diagonal, it reaches the cells of the other part
                    auto fine_outer_corner = difference(intersection(translate(fine_inner_corner, dir), mesh[mesh_id_t::reference][level]),
                                                        mesh.domain(level));
                    return difference(intersection(fine_outer_corner.on(proj_level), mesh[mesh_id_t::reference][proj_level]),
                                      mesh.domain(proj_level))
                        .on(proj_level);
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
}
