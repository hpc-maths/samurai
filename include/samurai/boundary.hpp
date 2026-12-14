#pragma once
#include <array>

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
        // The boundary cells in `direction` of the cell arrays that `for_each_cells` gives, of the
        // levels from `first_level` to `last_level`, at `level`.
        template <class Mesh, class ForEachCells>
        auto boundary_cells_of_levels(const Mesh& mesh,
                                      std::size_t level,
                                      std::size_t first_level,
                                      std::size_t last_level,
                                      const DirectionVector<Mesh::dim>& direction,
                                      ForEachCells&& for_each_cells)
        {
            using lca_t = typename Mesh::lca_type;
            using lcl_t = typename Mesh::lcl_type;

            lcl_t boundary_lcl(level, mesh.origin_point(), mesh.scaling_factor());
            for_each_cells(
                [&](const auto& cells)
                {
                    for (std::size_t l = first_level; l <= last_level; ++l)
                    {
                        intersection(cells[l], mesh.domain_face(l, direction))
                            .on(level)(
                                [&](const auto& i, const auto& index)
                                {
                                    boundary_lcl[index].add_interval(i);
                                });
                    }
                });
            return lca_t(boundary_lcl);
        }

        // The ghosts of `level` within `width` cells of the faces in `direction` that
        // update_outer_ghosts writes in that direction (see outer_layers_given_by_directions).
        template <class Mesh, class ForEachCells>
        auto outer_layer_written_in_direction(const Mesh& mesh,
                                              std::size_t level,
                                              const DirectionVector<Mesh::dim>& direction,
                                              int width,
                                              ForEachCells&& for_each_cells)
        {
            using lca_t = typename Mesh::lca_type;
            using lcl_t = typename Mesh::lcl_type;

            auto domain = self(mesh.domain(level));
            lcl_t written(level, mesh.origin_point(), mesh.scaling_factor());
            auto add = [&](const auto& i, const auto& index)
            {
                written[index].add_interval(i);
            };

            // at the iteration of `level`: the ghosts facing a boundary cell of `level` or finer
            const auto boundary_cells = boundary_cells_of_levels(mesh, level, level, mesh.max_level(), direction, for_each_cells);
            for (int layer = 1; layer <= width; ++layer)
            {
                difference(translate(boundary_cells, layer * direction), domain)(add);
            }

            // at the iteration of level - 1: the ghosts that predict_bc copies from a parent facing a
            // boundary cell of level - 1, as bc_prediction_table finds them
            if (level > 0)
            {
                const auto parent_cells = boundary_cells_of_levels(mesh, level - 1, level - 1, level - 1, direction, for_each_cells);
                auto parent_domain      = self(mesh.domain(level - 1));
                lcl_t parents(level - 1, mesh.origin_point(), mesh.scaling_factor());
                for (int layer = 1; layer <= (mesh.ghost_width() + 1) / 2; ++layer)
                {
                    difference(translate(parent_cells, layer * direction), parent_domain)(
                        [&](const auto& i, const auto& index)
                        {
                            parents[index].add_interval(i);
                        });
                }
                const int prediction_width = mesh.ghost_width();
                const lca_t parent_ghosts(parents);
                const auto face_layers  = domain_face_outer_layer(mesh, level, direction, prediction_width);
                const auto later_layers = outer_layer_of_later_directions(mesh, level, direction, prediction_width);
                difference(intersection(self(parent_ghosts).on(level), face_layers), later_layers)(add);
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
     * update_outer_ghosts. The cells of the mesh are the cell arrays that `for_each_cells` gives
     * (under MPI, the cells of the rank and those of its neighbours). Empty for a periodic direction.
     *
     * Direction after direction, the update writes a ghost of `level` at the iteration of `level` when
     * it faces a boundary cell of `level` or finer (B.C., polynomial extrapolation, projection of the
     * B.C.), then at the iteration of level - 1, when its parent faces a boundary cell of level - 1,
     * it predicts it from that parent (predict_bc), unless it lies within the ghost width of the faces
     * of a later direction (see outer_layer_of_later_directions). A direction whose boundary cell is
     * coarser than level - 1 does not write the ghost at all. At a re-entrant corner, where the outer
     * layers of several directions overlap, the direction that writes a ghost last gives its value:
     * the prediction if there is one, otherwise the last direction that writes it at the iteration of
     * `level`. A ghost that no direction writes keeps the value it had; the last direction whose
     * layers hold it gives it then.
     *
     * It is the rule that tells which rank fills a ghost outside the domain under MPI (see
     * for_each_owned_outer_ghosts): these sets are disjoint and cover the outer layers.
     */
    template <class Mesh, class ForEachCells>
    auto outer_layers_given_by_directions(const Mesh& mesh, std::size_t level, int width, ForEachCells&& for_each_cells)
    {
        using lca_t                        = typename Mesh::lca_type;
        using lcl_t                        = typename Mesh::lcl_type;
        constexpr std::size_t n_directions = 2 * Mesh::dim;

        std::array<lca_t, n_directions> written;
        for_each_cartesian_direction<Mesh::dim>(
            [&](auto axis, const auto& direction)
            {
                if (!mesh.is_periodic(axis))
                {
                    written[cartesian_direction_index(axis, direction)] = detail::outer_layer_written_in_direction(mesh,
                                                                                                                   level,
                                                                                                                   direction,
                                                                                                                   width,
                                                                                                                   for_each_cells);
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
