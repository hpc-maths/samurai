#pragma once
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
     * directions: update_outer_ghosts fills it in each of them in turn, so the last direction gives
     * its value, and the ghosts of this set are those that `direction` does not have the last word on.
     * It depends on the domain alone: it is the same on every rank. Empty on a box.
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
