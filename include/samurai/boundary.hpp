#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <type_traits>
#include <utility>

#include "bc/polynomial_extrapolation_formula.hpp"
#include "static_dispatch.hpp"
#include "stencil.hpp"

namespace samurai
{
    template <class Mesh, class Vector>
    auto
    boundary_layer(const Mesh& mesh, const typename Mesh::lca_type& domain, std::size_t level, const Vector& direction, std::size_t layer_width)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        const auto& cells = mesh[mesh_id_t::cells][level];
        // Negate in the signed coordinate type: negating the unsigned width would wrap around.
        const auto width = static_cast<typename Mesh::interval_t::value_t>(layer_width);

        return difference(cells, translate(self(domain).on(level), -width * direction));
    }

    template <class Mesh, class Vector>
    SAMURAI_INLINE auto domain_boundary_layer(const Mesh& mesh, std::size_t level, const Vector& direction, std::size_t layer_width)
    {
        return boundary_layer(mesh, mesh.domain(level), level, direction, layer_width);
    }

    template <class Mesh, class Vector>
    SAMURAI_INLINE auto subdomain_boundary_layer(const Mesh& mesh, std::size_t level, const Vector& direction, std::size_t layer_width)
    {
        return boundary_layer(mesh, mesh.subdomain(level), level, direction, layer_width);
    }

    template <class Mesh, class Vector>
    SAMURAI_INLINE auto domain_boundary(const Mesh& mesh, std::size_t level, const Vector& direction)
    {
        return domain_boundary_layer(mesh, level, direction, 1);
    }

    template <class Mesh, class Vector>
    SAMURAI_INLINE auto subdomain_boundary(const Mesh& mesh, std::size_t level, const Vector& direction)
    {
        return subdomain_boundary_layer(mesh, level, direction, 1);
    }

    template <class Mesh>
    SAMURAI_INLINE auto domain_boundary(const Mesh& mesh, std::size_t level)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        const auto& cells = mesh[mesh_id_t::cells][level];

        return difference(cells, contract(self(mesh.domain(level)), 1));
    }

    namespace detail
    {
        // domain_boundary(mesh, level, direction) as a level cell array: the
        // cells of `level` next to the boundary in `direction`. The cells are
        // in the domain, so they are found in its face, not by going through
        // every cell of the level.
        template <class Mesh>
        auto domain_boundary_cells(const Mesh& mesh, std::size_t level, const DirectionVector<Mesh::dim>& direction)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            return typename Mesh::lca_type(intersection(mesh[mesh_id_t::cells][level], mesh.domain_face(level, direction)));
        }
    }

    template <class Mesh>
    auto domain_boundary_outer_layer(const Mesh& mesh, std::size_t level, int layer_width)
    {
        using lca_t = typename Mesh::lca_type;
        using lcl_t = typename Mesh::lcl_type;

        auto domain = self(mesh.domain(level));

        lcl_t outer_boundary_lcl(level, mesh.origin_point(), mesh.scaling_factor());

        for_each_cartesian_direction<Mesh::dim>(
            [&](const auto& direction)
            {
                const auto inner_boundary = detail::domain_boundary_cells(mesh, level, direction);
                for (int layer = 1; layer <= layer_width; ++layer)
                {
                    auto outer_layer = difference(translate(inner_boundary, layer * direction), domain);
                    outer_layer(
                        [&](const auto& i, const auto& index)
                        {
                            outer_boundary_lcl[index].add_interval({i});
                        });
                }
            });
        return lca_t(outer_boundary_lcl);
    }

    template <class Mesh>
    auto domain_boundary_outer_layer(const Mesh& mesh, std::size_t level, const DirectionVector<Mesh::dim>& direction, int layer_width)
    {
        using lca_t = typename Mesh::lca_type;
        using lcl_t = typename Mesh::lcl_type;

        auto domain = self(mesh.domain(level));

        lcl_t outer_boundary_lcl(level, mesh.origin_point(), mesh.scaling_factor());

        const auto inner_boundary = detail::domain_boundary_cells(mesh, level, direction);
        for (int layer = 1; layer <= layer_width; ++layer)
        {
            auto outer_layer = difference(translate(inner_boundary, layer * direction), domain);
            outer_layer(
                [&](const auto& i, const auto& index)
                {
                    outer_boundary_lcl[index].add_interval({i});
                });
        }
        return lca_t(outer_boundary_lcl);
    }

    /**
     * The ghosts of `level` outside the domain within `width` cells of its faces in `direction`. It
     * depends on the domain alone, not on the cells: it is the same on every rank.
     */
    template <class Mesh>
    auto domain_face_outer_layer(const Mesh& mesh, std::size_t level, const DirectionVector<Mesh::dim>& direction, int width)
    {
        using lca_t = typename Mesh::lca_type;
        using lcl_t = typename Mesh::lcl_type;

        auto domain      = self(mesh.domain(level));
        const auto& face = mesh.domain_face(level, direction);
        lcl_t outer_layer(level, mesh.origin_point(), mesh.scaling_factor());
        for (int layer = 1; layer <= width; ++layer)
        {
            difference(translate(face, layer * direction), domain)(
                [&](const auto& i, const auto& index)
                {
                    outer_layer[index].add_interval({i});
                });
        }
        return lca_t(outer_layer);
    }

    /**
     * The number of ghost layers outside a domain that is not a box that update_outer_ghosts fills at
     * `level` in each direction, whatever the B.C. of the field: the ghost width from the min level
     * up, and below it, where only the projection of the B.C. fills them, half of it.
     */
    template <class Mesh>
    int outer_ghost_layers(const Mesh& mesh, std::size_t level)
    {
        return level < mesh.min_level() ? (mesh.ghost_width() + 1) / 2 : mesh.ghost_width();
    }

    /**
     * The ghosts of `level` outside the domain within `width` cells of its faces in the cartesian
     * directions that come after `direction` in for_each_cartesian_direction, periodic directions
     * left out. At a re-entrant corner of the domain, a ghost lies beyond the faces of several
     * directions: predict_bc leaves the ghosts of this set to the later directions (see
     * bc_prediction_table and outer_layers_given_by_directions). It depends on the domain alone: it is
     * the same on every rank. Empty on a box.
     */
    template <class Mesh>
    auto outer_layer_of_later_directions(const Mesh& mesh, std::size_t level, const DirectionVector<Mesh::dim>& direction, int width)
    {
        using lca_t = typename Mesh::lca_type;
        using lcl_t = typename Mesh::lcl_type;

        lcl_t later_lcl(level, mesh.origin_point(), mesh.scaling_factor());
        if (mesh.domain().is_box())
        {
            return lca_t(later_lcl);
        }

        bool later = false;
        for_each_cartesian_direction<Mesh::dim>(
            [&](auto direction_index, const auto& other)
            {
                if (later && !mesh.is_periodic(direction_index))
                {
                    for_each_interval(domain_face_outer_layer(mesh, level, other, width),
                                      [&](std::size_t, const auto& i, const auto& index)
                                      {
                                          later_lcl[index].add_interval(i);
                                      });
                }
                if (other == direction)
                {
                    later = true;
                }
            });
        return lca_t(later_lcl);
    }

    namespace detail
    {
        // The cells a selection of the ghosts outside the domain reads, those of `mesh`: its cells, the
        // union of its finer cells and its reference.
        template <class Mesh>
        struct MeshCellSets
        {
            using mesh_id_t = typename Mesh::mesh_id_t;

            const Mesh& mesh;

            const auto& cells(std::size_t level) const
            {
                return mesh[mesh_id_t::cells][level];
            }

            const auto& union_cells(std::size_t level) const
            {
                return mesh.get_union()[level];
            }

            const auto& reference(std::size_t level) const
            {
                return mesh[mesh_id_t::reference][level];
            }
        };

        template <class Mesh>
        MeshCellSets(const Mesh&) -> MeshCellSets<Mesh>;

        // The cells of `reference` on which `stencil` can be laid: one copy of `reference` per stencil
        // cell, translated back by its offset (see stencil_origins_in_reference).
        template <class Reference, std::size_t stencil_size, std::size_t dim, std::size_t... Is>
        auto stencil_origins_in(const Reference& reference, const Stencil<stencil_size, dim>& stencil, std::index_sequence<Is...>)
        {
            static_assert(stencil_size >= 2, "intersection requires at least two sets");
            return intersection(translate(reference, DirectionVector<dim>(-xt::view(stencil, Is)))...);
        }

        /**
         * The cells of @a level whose cell at @a offset is a ghost outside the domain, in the reference
         * of @a sets: the ghosts outside the domain, pulled back by @a offset.
         *
         * The ghosts of a boundary cell are its outer ghosts only when the domain is at least as thick as
         * the ghost width around them. Across a slit, or a gap between two parts of the domain along a
         * diagonal, the cell at @a offset can be a cell of the domain on the other side, which this leaves
         * out. This is the convention of domain_boundary_outer_layer: boundary cells pushed out by the
         * offset, minus the whole domain.
         */
        template <class Mesh, class Sets>
        auto cells_facing_an_outer_ghost(const Mesh& mesh, const Sets& sets, std::size_t level, const DirectionVector<Mesh::dim>& offset)
        {
            return translate(difference(sets.reference(level), mesh.domain(level)), DirectionVector<Mesh::dim>(-offset));
        }

        template <class Mesh>
        auto cells_facing_an_outer_ghost(const Mesh& mesh, std::size_t level, const DirectionVector<Mesh::dim>& offset)
        {
            return cells_facing_an_outer_ghost(mesh, MeshCellSets{mesh}, level, offset);
        }

        /**
         * For each ghost layer from @a first_layer to @a last_layer, calls f(stencil_size, layer), where
         * stencil_size is a std::integral_constant: the size of the line stencil of the polynomial
         * extrapolation that ends on the ghost of that layer.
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

        //////////////////////////////////////////////////////////////////////
        // The ghosts outside the domain that update_outer_ghosts writes in a direction, read from the
        // cells of `sets`. The write tables (bc/outer_ghost_tables.hpp) lay their stencils on them, with
        // the cells of the mesh; outer_layers_given_by_directions reads them to tell which direction
        // writes a ghost last, with the cells of a rank and of its neighbours.
        //////////////////////////////////////////////////////////////////////

        // The ghosts of `level` in the layer `layer` outside the domain in `direction`, facing the union:
        // those the projection of the B.C. fills with the mean of their children.
        template <class Mesh, class Sets>
        auto
        bc_projection_ghosts(const Mesh& mesh, const Sets& sets, std::size_t level, const DirectionVector<Mesh::dim>& direction, int layer)
        {
            // the boundary cells of the union pushed out by `layer`, minus the domain: across a part of the
            // domain thinner than `layer`, they reach cells of the domain
            auto boundary_cells = intersection(sets.union_cells(level), mesh.domain_face(level, direction));
            auto outside_layer  = difference(translate(boundary_cells, layer * direction), mesh.domain(level));
            return intersection(outside_layer, sets.reference(level)).on(level);
        }

        // The cells of `region` at `level` whose ghost of the layer `layer` in `direction` is a ghost
        // outside the domain in the reference: past the first layer, that ghost does not always exist,
        // and across a part of the domain thinner than the ghost width it is a cell of the domain.
        template <class Mesh, class Sets, class Region>
        auto cells_with_outer_ghost(const Mesh& mesh,
                                    const Sets& sets,
                                    std::size_t level,
                                    const DirectionVector<Mesh::dim>& direction,
                                    std::size_t layer,
                                    const Region& region)
        {
            return intersection(cells_facing_an_outer_ghost(mesh, sets, level, static_cast<int>(layer) * direction), sets.cells(level), region)
                .on(level);
        }

        // The boundary cells of `level` in `direction` whose ghost of the layer `layer` is a ghost outside
        // the domain: the B.C. fills the ghosts of its layers from them, and the polynomial extrapolation
        // those of the layers beyond.
        template <class Mesh, class Sets>
        auto boundary_cells_with_outer_ghost(const Mesh& mesh,
                                             const Sets& sets,
                                             std::size_t level,
                                             const DirectionVector<Mesh::dim>& direction,
                                             std::size_t layer)
        {
            auto boundary_cells = difference(sets.cells(level), translate(self(mesh.domain(level)), -direction));
            return cells_with_outer_ghost(mesh, sets, level, direction, layer, boundary_cells);
        }

        // The inner ghosts of the boundary of `level` in `direction` on which the extrapolation stencil of
        // `stencil_size` cells that ends on the ghost of the layer `layer` is laid: the ghosts of the
        // union in the last layer of the domain, with their whole stencil in the reference and the ghost
        // it ends on outside the domain.
        template <std::size_t stencil_size, class Mesh, class Sets>
        auto inner_ghost_extrapolation_origins(const Mesh& mesh,
                                               const Sets& sets,
                                               std::size_t level,
                                               const DirectionVector<Mesh::dim>& direction,
                                               std::size_t layer)
        {
            const auto stencil     = extrapolation_stencil<stencil_size>(layer, direction);
            const auto& domain     = mesh.domain(level);
            auto last_domain_layer = difference(domain, translate(domain, -direction));
            // the translations keep their offsets by value: nothing refers to the local stencil
            auto origins = intersection(stencil_origins_in(sets.reference(level), stencil, std::make_index_sequence<stencil_size>{}),
                                        cells_facing_an_outer_ghost(mesh, sets, level, static_cast<int>(layer) * direction),
                                        last_domain_layer,
                                        sets.union_cells(level))
                               .on(level);
            return difference(origins, sets.cells(level)).on(level);
        }

        // The ghosts of `level` below the `n_layers` layers of B.C. ghosts of the boundary cells of
        // level - 1 outside the domain in `direction`: those predict_bc copies from their parent. With
        // `outer_width` > 0, on a domain that is not a box, only those within `outer_width` cells of the
        // faces in `direction`, without those within `outer_width` cells of the faces of the directions
        // after it: the prediction runs once every direction has filled the ghosts of `level`, and must
        // not take over the ghosts that a later direction gives the value of (see
        // outer_layer_of_later_directions).
        template <class Mesh, class Sets>
        auto bc_prediction_ghosts(const Mesh& mesh,
                                  const Sets& sets,
                                  std::size_t level,
                                  const DirectionVector<Mesh::dim>& direction,
                                  std::size_t n_layers,
                                  std::size_t outer_width)
        {
            using lca_t = typename Mesh::lca_type;
            using lcl_t = typename Mesh::lcl_type;

            const std::size_t parent_level = level - 1;
            auto parent_domain             = self(mesh.domain(parent_level));
            const lca_t parent_boundary(intersection(sets.cells(parent_level), mesh.domain_face(parent_level, direction)));
            lcl_t parents(parent_level, mesh.origin_point(), mesh.scaling_factor());
            for (int layer = 1; layer <= static_cast<int>(n_layers); ++layer)
            {
                difference(translate(parent_boundary, layer * direction), parent_domain)(
                    [&](const auto& i, const auto& index)
                    {
                        parents[index].add_interval({i});
                    });
            }
            const lca_t bc_ghosts(parents);
            auto ghosts = intersection(bc_ghosts, sets.reference(level)).on(level);
            if (outer_width == 0)
            {
                return lca_t(ghosts);
            }
            const int width = static_cast<int>(outer_width);
            return lca_t(difference(intersection(ghosts, domain_face_outer_layer(mesh, level, direction, width)),
                                    outer_layer_of_later_directions(mesh, level, direction, width)));
        }

        // The number of ghost layers outside a domain that is not a box that the projection of the B.C.
        // fills, and the number of layers of B.C. ghosts whose children predict_bc fills: half the ghost
        // width, whatever the B.C. (see outer_ghost_layers).
        template <class Mesh>
        std::size_t outer_half_ghost_width(const Mesh& mesh)
        {
            return static_cast<std::size_t>(mesh.ghost_width() + 1) / 2;
        }

        // The cells of the meshes that `for_each_mesh` gives (under MPI, the mesh of a rank and those of
        // its neighbours) that the selections of the ghosts of `level` outside the domain read: the cells
        // of `level` and of level - 1, the union of the finer cells and the reference at `level`.
        template <class Mesh>
        class GatheredCellSets
        {
          public:

            using lca_t = typename Mesh::lca_type;

            template <class ForEachMesh>
            GatheredCellSets(const Mesh& mesh, std::size_t level, ForEachMesh&& for_each_mesh)
                : m_level(level)
            {
                using mesh_id_t = typename Mesh::mesh_id_t;
                using lcl_t     = typename Mesh::lcl_type;

                lcl_t gathered_cells(level, mesh.origin_point(), mesh.scaling_factor());
                lcl_t gathered_coarser_cells(level > 0 ? level - 1 : 0, mesh.origin_point(), mesh.scaling_factor());
                lcl_t gathered_union_cells(level, mesh.origin_point(), mesh.scaling_factor());
                lcl_t gathered_reference(level, mesh.origin_point(), mesh.scaling_factor());
                auto add = [](lcl_t& lcl, auto&& set)
                {
                    set(
                        [&](const auto& i, const auto& index)
                        {
                            lcl[index].add_interval(i);
                        });
                };
                for_each_mesh(
                    [&](const auto& m)
                    {
                        add(gathered_cells, self(m[mesh_id_t::cells][level]));
                        if (level > 0)
                        {
                            add(gathered_coarser_cells, self(m[mesh_id_t::cells][level - 1]));
                        }
                        for (std::size_t l = level + 1; l <= mesh.max_level(); ++l)
                        {
                            add(gathered_union_cells, self(m[mesh_id_t::cells][l]).on(level));
                        }
                        add(gathered_reference, self(m[mesh_id_t::reference][level]));
                    });
                m_cells         = lca_t(gathered_cells);
                m_coarser_cells = lca_t(gathered_coarser_cells);
                m_union         = lca_t(gathered_union_cells);
                m_reference     = lca_t(gathered_reference);
            }

            const lca_t& cells(std::size_t level) const
            {
                assert(level == m_level || level + 1 == m_level);
                return level == m_level ? m_cells : m_coarser_cells;
            }

            const lca_t& union_cells([[maybe_unused]] std::size_t level) const
            {
                assert(level == m_level);
                return m_union;
            }

            const lca_t& reference([[maybe_unused]] std::size_t level) const
            {
                assert(level == m_level);
                return m_reference;
            }

          private:

            std::size_t m_level;
            lca_t m_cells;
            lca_t m_coarser_cells;
            lca_t m_union;
            lca_t m_reference;
        };

        // The ghosts of `level` outside the domain in `direction` that update_outer_ghosts writes in that
        // direction, from the cells of `sets` (see outer_layers_given_by_directions): the same selections
        // as its write tables, at the same levels.
        template <class Mesh, class Sets>
        auto
        outer_layer_written_in_direction(const Mesh& mesh, const Sets& sets, std::size_t level, const DirectionVector<Mesh::dim>& direction)
        {
            using lca_t = typename Mesh::lca_type;
            using lcl_t = typename Mesh::lcl_type;

            const auto ghost_width = static_cast<std::size_t>(mesh.ghost_width());
            lcl_t written(level, mesh.origin_point(), mesh.scaling_factor());
            auto add = [&](auto&& ghosts)
            {
                ghosts(
                    [&](const auto& i, const auto& index)
                    {
                        written[index].add_interval(i);
                    });
            };

            // at the iteration of `level`: the projection of the B.C. of level + 1
            if (level < mesh.max_level())
            {
                for (std::size_t layer = 1; layer <= outer_half_ghost_width(mesh); ++layer)
                {
                    add(bc_projection_ghosts(mesh, sets, level, direction, static_cast<int>(layer)));
                }
            }
            if (level >= mesh.min_level())
            {
                // the B.C. and the polynomial extrapolation beyond its layers, from the boundary cells
                for (std::size_t layer = 1; layer <= ghost_width; ++layer)
                {
                    const auto offset = static_cast<int>(layer) * direction;
                    add(translate(boundary_cells_with_outer_ghost(mesh, sets, level, direction, layer), offset));
                }
                // the polynomial extrapolation from the inner ghosts
                for_each_extrapolated_ghost_layer(
                    2,
                    ghost_width,
                    [&](auto stencil_size_, std::size_t layer)
                    {
                        static constexpr std::size_t stencil_size = decltype(stencil_size_)::value;
                        const auto offset                         = static_cast<int>(layer) * direction;
                        add(translate(inner_ghost_extrapolation_origins<stencil_size>(mesh, sets, level, direction, layer), offset));
                    });
            }
            // at the iteration of level - 1: the prediction of the B.C. ghosts of level - 1
            if (level > mesh.min_level() && level <= mesh.max_level())
            {
                add(self(bc_prediction_ghosts(mesh, sets, level, direction, outer_half_ghost_width(mesh), ghost_width)));
            }
            return lca_t(written);
        }
    }

    /**
     * The index of a cartesian direction in the order of for_each_cartesian_direction: +x, -x, +y, -y
     * (+z, -z).
     */
    template <std::size_t dim>
    std::size_t cartesian_direction_index(std::size_t axis, const DirectionVector<dim>& direction)
    {
        return 2 * axis + (direction[axis] < 0 ? 1 : 0);
    }

    /**
     * For each cartesian direction, in the order of for_each_cartesian_direction (see
     * cartesian_direction_index), the ghosts of `level` outside a domain that is not a box, within
     * `width` cells of its faces in that direction, whose value that direction gives at the end of
     * update_outer_ghosts. The cells of the mesh are those of the meshes that `for_each_mesh` gives
     * (under MPI, the mesh of the rank and those of its neighbours): their cells, the union of their
     * finer cells and their reference. Empty for a periodic direction.
     *
     * Direction after direction, the update writes a ghost of `level` at the iteration of `level`
     * (projection of the B.C., B.C., polynomial extrapolation), then predicts it from its parent at the
     * iteration of level - 1 (predict_bc). A direction writes the ghosts its write tables select, and
     * these selections read the cells: the ghost must face a boundary cell, or an inner ghost of the
     * union whose whole extrapolation stencil is in the reference, or have a parent that faces a
     * boundary cell of level - 1 and lie outside the layers of the later directions (see
     * outer_layer_of_later_directions). detail::outer_layer_written_in_direction calls the same
     * selections. At a re-entrant corner, where the outer layers of several directions overlap, the
     * direction that writes a ghost last gives its value: the prediction if there is one, otherwise
     * the last direction that writes it at the iteration of `level`. A ghost that no direction writes
     * keeps the value it had; the last direction whose layers hold it gives it then.
     *
     * It is the rule that tells which rank fills a ghost outside the domain under MPI (see
     * for_each_owned_outer_ghosts): these sets are disjoint and cover the outer layers.
     */
    template <class Mesh, class ForEachMesh>
    auto outer_layers_given_by_directions(const Mesh& mesh, std::size_t level, int width, ForEachMesh&& for_each_mesh)
    {
        using lca_t                        = typename Mesh::lca_type;
        using lcl_t                        = typename Mesh::lcl_type;
        constexpr std::size_t n_directions = 2 * Mesh::dim;

        const detail::GatheredCellSets<Mesh> sets(mesh, level, std::forward<ForEachMesh>(for_each_mesh));
        std::array<lca_t, n_directions> written;
        for_each_cartesian_direction<Mesh::dim>(
            [&](auto axis, const auto& direction)
            {
                if (!mesh.is_periodic(axis))
                {
                    written[cartesian_direction_index(axis, direction)] = detail::outer_layer_written_in_direction(mesh, sets, level, direction);
                }
            });

        // the ghosts the directions before (after) each direction write
        auto union_of = [&](std::size_t first, std::size_t last)
        {
            lcl_t lcl(level, mesh.origin_point(), mesh.scaling_factor());
            for (std::size_t k = first; k < last; ++k)
            {
                for_each_interval(written[k],
                                  [&](std::size_t, const auto& i, const auto& index)
                                  {
                                      lcl[index].add_interval(i);
                                  });
            }
            return lca_t(lcl);
        };

        std::array<lca_t, n_directions> given;
        for_each_cartesian_direction<Mesh::dim>(
            [&](auto axis, const auto& direction)
            {
                if (mesh.is_periodic(axis))
                {
                    return;
                }
                const std::size_t k = cartesian_direction_index(axis, direction);
                const auto before   = union_of(0, k);
                const auto after    = union_of(k + 1, n_directions);
                const auto layers   = domain_face_outer_layer(mesh, level, direction, width);
                const auto later    = outer_layer_of_later_directions(mesh, level, direction, width);
                // the ghosts this direction writes, and those of its last layers that no earlier
                // direction writes, unless a later direction writes them
                given[k] = lca_t(difference(intersection(layers, union_(written[k], difference(layers, later, before))), after));
            });
        return given;
    }

    template <class Mesh, class Subset, std::size_t stencil_size, class Equation, std::size_t nb_equations, class Func>
    void for_each_stencil_on_boundary(const Mesh& mesh,
                                      const Subset& boundary_region,
                                      const StencilAnalyzer<stencil_size, Mesh::dim>& stencil,
                                      const std::array<Equation, nb_equations>& equations,
                                      Func&& func)
    {
        using mesh_id_t         = typename Mesh::mesh_id_t;
        using equation_coeffs_t = typename Equation::equation_coeffs_t;

        for_each_level(mesh,
                       [&](std::size_t level)
                       {
                           auto bdry = intersection(mesh[mesh_id_t::cells][level], boundary_region).on(level);

                           std::array<equation_coeffs_t, nb_equations> equations_coeffs;
                           for (std::size_t i = 0; i < nb_equations; ++i)
                           {
                               equations_coeffs[i].ghost_index    = equations[i].ghost_index;
                               equations_coeffs[i].stencil_coeffs = equations[i].get_stencil_coeffs(mesh.cell_length(level));
                               equations_coeffs[i].rhs_coeffs     = equations[i].get_rhs_coeffs(mesh.cell_length(level));
                           }
                           for_each_stencil(mesh,
                                            bdry,
                                            stencil,
                                            [&](auto& cells)
                                            {
                                                func(cells, equations_coeffs);
                                            });
                       });
    }
}
