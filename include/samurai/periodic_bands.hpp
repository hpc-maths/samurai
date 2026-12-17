// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

#include <xtensor/containers/xfixed.hpp>
#include <xtensor/views/xview.hpp>

#include "box.hpp"
#include "subset/node.hpp"

namespace samurai::detail
{
    // The periodic ghosts of `level` along the direction d and their images,
    // for a mesh and another set of cells (the same mesh, or the mesh of a
    // neighbour): the ghosts of one set whose image is in the other.
    //
    // The bands hold the cells of `level` within the ghost width of the lower
    // (min) and upper (max) faces of the domain in the direction d, below the
    // face (_m) and above it (_p). Across the other directions, they only span
    // the reference cells of `mesh` at `level`, not the whole domain: the
    // domain is global and grows with the number of ranks. A ghost and its
    // image share their coordinates across these directions, so no pair is
    // lost as long as one side of it is a reference cell of `mesh`: the two
    // traversals below take the reference cells of `mesh` as one of their sets.
    template <class Mesh>
    class PeriodicBands
    {
      public:

        using lca_type = typename Mesh::lca_type;
        using value_t  = typename Mesh::interval_t::value_t;

        PeriodicBands(const Mesh& mesh, std::size_t level, std::size_t d)
            : m_reference(mesh[Mesh::mesh_id_t::reference])
            , m_level(level)
            , m_min_m(level)
            , m_max_m(level)
            , m_min_p(level)
            , m_max_p(level)
        {
            using box_t               = Box<value_t, Mesh::dim>;
            constexpr std::size_t dim = Mesh::dim;

            const auto min_indices    = mesh.domain_min_indices();
            const auto max_indices    = mesh.domain_max_indices();
            const std::size_t delta_l = mesh.max_level() - level;
            const auto ghost_width    = mesh.ghost_width();

            xt::xtensor_fixed<value_t, xt::xshape<dim>> min_corner;
            xt::xtensor_fixed<value_t, xt::xshape<dim>> max_corner;
            for (std::size_t k = 0; k < dim; ++k)
            {
                min_corner[k] = (min_indices[k] >> delta_l) - ghost_width;
                max_corner[k] = (max_indices[k] >> delta_l) + ghost_width;
            }
            m_shift = mesh.periodic_shift(level, d);

            const auto& cells = m_reference[level];
            if (cells.empty())
            {
                return;
            }
            const auto cells_min = cells.min_indices();
            const auto cells_max = cells.max_indices();
            for (std::size_t k = 0; k < dim; ++k)
            {
                if (k != d)
                {
                    min_corner[k] = std::max(min_corner[k], cells_min[k]);
                    max_corner[k] = std::min(max_corner[k], cells_max[k]);
                    if (min_corner[k] >= max_corner[k])
                    {
                        return;
                    }
                }
            }

            auto band = [&](value_t start)
            {
                min_corner[d] = start;
                max_corner[d] = start + ghost_width;
                return lca_type(level, box_t(min_corner, max_corner));
            };
            m_min_m = band((min_indices[d] >> delta_l) - ghost_width);
            m_max_m = band((max_indices[d] >> delta_l) - ghost_width);
            m_min_p = band(min_indices[d] >> delta_l);
            m_max_p = band(max_indices[d] >> delta_l);
        }

        // Calls f(i, index, i_image, index_image) for each interval of the
        // reference cells of the mesh outside the domain along d whose
        // periodic image is in `images`: the ghosts of the mesh to fill
        // from `images`.
        template <class Images, class Func>
        void for_each_ghost_with_image_in(const Images& images, Func&& f) const
        {
            for_each_pair(m_reference, images, std::forward<Func>(f));
        }

        // Calls f(i, index, i_image, index_image) for each interval of the
        // cells of `ghosts` outside the domain along d whose periodic image
        // is a reference cell of the mesh: the cells of the mesh that fill
        // the ghosts of `ghosts`.
        template <class Ghosts, class Func>
        void for_each_ghost_of(const Ghosts& ghosts, Func&& f) const
        {
            for_each_pair(ghosts, m_reference, std::forward<Func>(f));
        }

      private:

        using ca_type = typename Mesh::ca_type;

        // Every pair (ghost in `ghosts`, image in `images`) with one side in
        // m_reference: the bands are restricted to it.
        template <class Ghosts, class Images, class Func>
        void for_each_pair(const Ghosts& ghosts, const Images& images, Func&& f) const
        {
            const auto level       = m_level;
            const auto& shift      = m_shift;
            const auto shift_x     = shift[0];
            const auto shift_index = xt::view(shift, xt::range(1, xt::placeholders::_));

            auto above = intersection(translate(intersection(images[level], m_min_p), shift), intersection(ghosts[level], m_max_p));
            above(
                [&](const auto& i, const auto& index)
                {
                    f(i, index, i - shift_x, index - shift_index);
                });
            auto below = intersection(translate(intersection(images[level], m_max_m), -shift), intersection(ghosts[level], m_min_m));
            below(
                [&](const auto& i, const auto& index)
                {
                    f(i, index, i + shift_x, index + shift_index);
                });
        }

        const ca_type& m_reference;
        std::size_t m_level;
        lca_type m_min_m;
        lca_type m_max_m;
        lca_type m_min_p;
        lca_type m_max_p;
        xt::xtensor_fixed<value_t, xt::xshape<Mesh::dim>> m_shift;
    };
}
