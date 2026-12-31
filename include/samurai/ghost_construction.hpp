// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <vector>

#include <xtensor/core/xeval.hpp>

#include "algorithm.hpp"
#include "algorithm/graduation.hpp"
#include "mpi/level_bounding_boxes.hpp"
#include "static_algorithm.hpp"
#include "stencil.hpp"
#include "subset/node.hpp"

// The parts of the ghost construction that do not depend on the kind of mesh.

namespace samurai::detail
{
    // Traverses the set expression `expr` and adds its intervals to `level_cells`.
    template <class LevelCellList, class Expr>
    void add_intervals_to(LevelCellList& level_cells, Expr&& expr)
    {
        expr(
            [&](const auto& interval, const auto& index_yz)
            {
                level_cells[index_yz].add_interval(interval);
            });
    }

    // Adds to `cell_list` the cells of `cells`, expanded by `radius` cells of their level in every
    // direction, diagonals included.
    template <class CellList, class CellArray>
    void add_expanded_cells(CellList& cell_list, const CellArray& cells, int radius)
    {
        for_each_interval(cells,
                          [&](std::size_t level, const auto& interval, const auto& index_yz)
                          {
                              auto& level_cells = cell_list[level];
                              static_nested_loop<CellArray::dim - 1>(
                                  -radius,
                                  radius + 1,
                                  [&](auto stencil)
                                  {
                                      auto index = xt::eval(index_yz + stencil);
                                      level_cells[index].add_interval({interval.start - radius, interval.end + radius});
                                  });
                          });
    }

    // The translations that move the cells of the finest level to their periodic images: none when
    // the mesh is not periodic.
    template <class Mesh>
    auto periodic_directions(const Mesh& mesh)
    {
        constexpr std::size_t dim = Mesh::dim;
        std::vector<DirectionVector<dim>> directions;
        if (mesh.is_periodic())
        {
            std::array<int, dim> nb_cells_finest_level;
            const auto min_indices = mesh.domain_min_indices();
            const auto max_indices = mesh.domain_max_indices();

            for (std::size_t d = 0; d != max_indices.size(); ++d)
            {
                nb_cells_finest_level[d] = max_indices[d] - min_indices[d];
            }
            directions = get_periodic_directions(nb_cells_finest_level, 0, mesh.periodicity());
        }
        return directions;
    }

    // Tells which cells can give a ghost to this rank, among the cells of the neighbours and the
    // periodic images of the cells of any rank.
    //
    // They give some only where they come close to its subdomain, and most of them do not: the
    // images of the cells of a rank that holds no cell near a periodic face, a neighbour through a
    // corner at the levels it holds far from the corner. Finding that a set expression is empty
    // still walks its rows, so a set expression on such cells is traversed only if their box at the
    // level, translated, is within `reach` cells of the box of the subdomain at the level.
    //
    // `reach` is a number of cells of the level of the cells that give the ghosts. It has to bound the
    // ghost construction the filter is used in: see Mesh_base::ghost_reach() for that of MRMesh.
    template <class Mesh>
    class GhostReachFilter
    {
      public:

        static constexpr std::size_t dim = Mesh::dim;
        using mesh_id_t                  = typename Mesh::mesh_id_t;

        GhostReachFilter(const Mesh& mesh, long long reach)
            : m_reach(reach)
        {
            const auto& neighbourhood = mesh.mpi_neighbourhood();
            if (!mesh.is_periodic() && neighbourhood.empty())
            {
                return;
            }
            // the mesh holds the boxes of its subdomain when there are several ranks
            m_subdomain_boxes = mesh.subdomain_boxes();
            if (m_subdomain_boxes.empty())
            {
                m_subdomain_boxes.resize(Mesh::ca_type::max_size + 1);
                for (std::size_t level = 0; level < m_subdomain_boxes.size(); ++level)
                {
                    m_subdomain_boxes[level] = bounding_box(mesh.subdomain(level));
                }
            }
            // only the periodic images of the own cells are filtered
            if (mesh.is_periodic())
            {
                m_own_boxes = level_bounding_boxes(mesh[mesh_id_t::cells]);
            }
            m_neighbour_boxes.reserve(neighbourhood.size());
            std::transform(neighbourhood.begin(),
                           neighbourhood.end(),
                           std::back_inserter(m_neighbour_boxes),
                           [](const auto& neighbour)
                           {
                               return level_bounding_boxes(neighbour.mesh[mesh_id_t::cells]);
                           });
        }

        // Whether the periodic image by `shift` of the cells of this rank at `level` can give a ghost
        // to this rank. Requires a periodic mesh.
        bool own_cells_reach(std::size_t level, const DirectionVector<dim>& shift) const
        {
            assert(!m_own_boxes.empty() && "own_cells_reach: the mesh is not periodic");
            return reaches(m_own_boxes, level, shift);
        }

        // Whether the cells at `level` of the k-th neighbour, translated by `shift`, can give a ghost
        // to this rank.
        bool neighbour_cells_reach(std::size_t k, std::size_t level, const DirectionVector<dim>& shift) const
        {
            return reaches(m_neighbour_boxes[k], level, shift);
        }

      private:

        bool reaches(const LevelBoundingBoxes& boxes, std::size_t level, const DirectionVector<dim>& shift) const
        {
            return translated_box_is_near<dim>(boxes[level], shift, m_subdomain_boxes[level], m_reach);
        }

        long long m_reach;
        LevelBoundingBoxes m_subdomain_boxes;
        LevelBoundingBoxes m_own_boxes;
        std::vector<LevelBoundingBoxes> m_neighbour_boxes;
    };

    // Calls f(level, source) for each neighbour and each level where its cells can give a ghost to this
    // rank, according to `filter`. `source` is the mesh of the neighbour.
    template <class Mesh, class Filter, class Func>
    void for_each_reaching_neighbour(const Mesh& mesh, const Filter& filter, Func&& f)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        DirectionVector<Mesh::dim> no_shift;
        no_shift.fill(0);

        const auto& neighbourhood = mesh.mpi_neighbourhood();
        for (std::size_t k = 0; k < neighbourhood.size(); ++k)
        {
            const auto& source = neighbourhood[k].mesh;
            for_each_level(source[mesh_id_t::cells],
                           [&](std::size_t level)
                           {
                               if (filter.neighbour_cells_reach(k, level, no_shift))
                               {
                                   f(level, source);
                               }
                           });
        }
    }

    // Calls f(level, source, shift) for each periodic image of cells that can give a ghost to this rank,
    // according to `filter`. `source` is the mesh that holds the cells, this one or that of a neighbour,
    // and `shift` moves its cells at `level` to their image. `directions` comes from
    // periodic_directions().
    template <class Mesh, class Filter, class Func>
    void for_each_reaching_periodic_image(const Mesh& mesh,
                                          const Filter& filter,
                                          const std::vector<DirectionVector<Mesh::dim>>& directions,
                                          Func&& f)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        auto for_each_image_of = [&](const auto& source, const auto& can_reach)
        {
            for_each_level(source[mesh_id_t::cells],
                           [&](std::size_t level)
                           {
                               const int delta_l = int(mesh.domain().level() - level);
                               for (const auto& direction : directions)
                               {
                                   const DirectionVector<Mesh::dim> shift = direction >> delta_l;
                                   if (can_reach(level, shift))
                                   {
                                       f(level, source, shift);
                                   }
                               }
                           });
        };

        for_each_image_of(mesh,
                          [&](std::size_t level, const auto& shift)
                          {
                              return filter.own_cells_reach(level, shift);
                          });

        const auto& neighbourhood = mesh.mpi_neighbourhood();
        for (std::size_t k = 0; k < neighbourhood.size(); ++k)
        {
            for_each_image_of(neighbourhood[k].mesh,
                              [&](std::size_t level, const auto& shift)
                              {
                                  return filter.neighbour_cells_reach(k, level, shift);
                              });
        }
    }

    // Adds the cells of the neighbours and their scheme ghosts that lie within `radius` cells of the
    // subdomain: the ghosts of this rank, and the cells at the interface with the other ranks.
    template <class Mesh, class CellList, class Filter>
    void add_neighbour_scheme_ghosts(const Mesh& mesh, CellList& cell_list, const Filter& filter, int radius)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        for_each_reaching_neighbour(mesh,
                                    filter,
                                    [&](std::size_t level, const auto& source)
                                    {
                                        add_intervals_to(cell_list[level],
                                                         intersection(nestedExpand(source[mesh_id_t::cells][level], radius),
                                                                      nestedExpand(mesh.subdomain(level), radius)));
                                    });
    }

    // The same for the periodic images of the cells of this rank and of its neighbours.
    template <class Mesh, class CellList, class Filter>
    void add_periodic_scheme_ghosts(const Mesh& mesh,
                                    CellList& cell_list,
                                    const Filter& filter,
                                    const std::vector<DirectionVector<Mesh::dim>>& directions,
                                    int radius)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        for_each_reaching_periodic_image(mesh,
                                         filter,
                                         directions,
                                         [&](std::size_t level, const auto& source, const auto& shift)
                                         {
                                             add_intervals_to(
                                                 cell_list[level],
                                                 intersection(nestedExpand(translate(source[mesh_id_t::cells][level], shift), radius),
                                                              nestedExpand(mesh.subdomain(level), radius)));
                                         });
    }
}
