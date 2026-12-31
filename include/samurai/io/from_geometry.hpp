// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause


#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <stdexcept>

#include "../algorithm.hpp"
#include "../cell_array.hpp"
#include "../cell_list.hpp"
#include "../geometry/surface.hpp"
#include "../geometry/surface_io.hpp"
#include "../static_algorithm.hpp"

namespace samurai
{
    /**
     * Builds cells around a surface: the cells of `max_level` that the surface goes through.
     *
     * The first cells cover the bounding box of the surface, with a margin of two cells, at `start_level`. A
     * cell of level l has the length L / 2^l, where L is the largest length of this bounding box.
     *
     * The result is not graded: see `make_graduation()`.
     *
     * @param surface the surface
     * @param start_level the level of the first cells
     * @param max_level the level of the cells the surface goes through
     * @param keep_outside also keep the other cells whose center is outside the surface, as large as possible
     * @param keep_inside also keep the other cells whose center is inside the surface, as large as possible
     */
    template <std::size_t dim>
    CellArray<dim>
    from_geometry(const Surface<dim>& surface, std::size_t start_level, std::size_t max_level, bool keep_outside = false, bool keep_inside = false)
    {
        if (start_level > max_level || max_level > CellArray<dim>::max_size)
        {
            throw std::invalid_argument("samurai::from_geometry: the levels must satisfy start_level <= max_level <= "
                                        + std::to_string(CellArray<dim>::max_size) + ".");
        }
        using cl_type = CellList<dim>;
        using value_t = typename cl_type::lcl_type::interval_t::value_t;
        using yz_t    = xt::xtensor_fixed<value_t, xt::xshape<dim - 1>>;

        const auto box = surface.bounding_box();
        double length  = 0.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            length = std::max(length, box.max_corner()[d] - box.min_corner()[d]);
        }
        if (!(length > 0.))
        {
            throw std::invalid_argument("samurai::from_geometry: the surface is empty.");
        }

        const double dx = cell_length(length, start_level);
        auto origin     = box.min_corner();
        std::array<value_t, dim> nb_cells;
        for (std::size_t d = 0; d < dim; ++d)
        {
            origin[d] -= 2. * dx;
            nb_cells[d] = static_cast<value_t>(std::ceil((box.max_corner()[d] - box.min_corner()[d]) / dx)) + 4;
        }

        cl_type kept(origin, length);
        cl_type first(origin, length);
        yz_t index;
        index.fill(0);
        for (bool done = false; !done;)
        {
            first[start_level][index].add_interval({0, nb_cells[0]});
            done = true;
            for (std::size_t d = 1; d < dim && done; ++d)
            {
                done         = ++index[d - 1] == nb_cells[d];
                index[d - 1] = done ? 0 : index[d - 1];
            }
        }

        CellArray<dim> candidates{first, false};
        for (std::size_t level = start_level; level <= max_level; ++level)
        {
            cl_type next(origin, length);
            for_each_cell(candidates[level],
                          [&](const auto& cell)
                          {
                              typename Surface<dim>::point_t min_corner;
                              typename Surface<dim>::point_t max_corner;
                              typename Surface<dim>::point_t center;
                              yz_t yz;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  min_corner[d] = cell.corner(d);
                                  max_corner[d] = cell.corner(d) + cell.length;
                                  center[d]     = cell.center(d);
                                  if (d > 0)
                                  {
                                      yz[d - 1] = cell.indices[d];
                                  }
                              }
                              const auto i = cell.indices[0];
                              if (!surface.meets(min_corner, max_corner))
                              {
                                  if ((keep_inside || keep_outside) && (surface.contains(center) ? keep_inside : keep_outside))
                                  {
                                      kept[level][yz].add_point(i);
                                  }
                              }
                              else if (level == max_level)
                              {
                                  kept[level][yz].add_point(i);
                              }
                              else
                              {
                                  static_nested_loop<dim - 1, 0, 2>(
                                      [&](const auto& child)
                                      {
                                          next[level + 1][2 * yz + child].add_interval({2 * i, 2 * i + 2});
                                      });
                              }
                          });
            candidates = {next, false};
        }
        return {kept, true};
    }

    /// Builds cells around the surface of a file (see `read_surface()`).
    template <std::size_t dim>
    CellArray<dim> from_geometry(const std::filesystem::path& input_file,
                                 std::size_t start_level,
                                 std::size_t max_level,
                                 bool keep_outside = false,
                                 bool keep_inside  = false)
    {
        return from_geometry(read_surface<dim>(input_file), start_level, max_level, keep_outside, keep_inside);
    }
}
