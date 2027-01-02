// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../../algorithm/graduation.hpp"
#include "../../cell_flag.hpp"
#include "../../mr/config.hpp"
#include "../../mr/operators.hpp"
#include "multiresolution.hpp"

// Mesh adaptation of a discontinuous Galerkin field, driven by the norm of its details.
namespace samurai::dg
{
    /**
     * The detail of the cells of the row `i` of `level`: calls f(ii, value) for the cell ii of the row, where
     *     value = |P|^(-1/2) || u - Pi_P u ||_L2(P)
     * is the root mean square over the cell P of the difference between the solution on its children and its
     * L2 projection Pi_P u on P. This is the Euclidean norm of the multiwavelet coefficients of P, without
     * the multiwavelets (Gerhard, Mueller and Sikstel, 2022). Needs the ghosts of u.
     */
    template <std::size_t degree, class Field, class Interval, class Index, class Func>
    void for_each_detail(const Field& u, std::size_t level, const Interval& i, const Index& index, Func&& f)
    {
        constexpr std::size_t dim        = Field::dim;
        constexpr std::size_t n          = Field::n_comp;
        constexpr std::size_t n_children = std::size_t{1} << dim;

        std::array<std::array<std::size_t, dim>, n_children> children;
        std::array<std::size_t, n_children> first;
        std::size_t c = 0;
        detail::for_each_child(u.mesh(),
                               level,
                               i,
                               index,
                               [&](const auto& child, std::size_t first_child)
                               {
                                   children[c] = child;
                                   first[c]    = first_child;
                                   ++c;
                               });

        for (std::size_t ii = 0; ii < i.size(); ++ii)
        {
            std::array<double, n> parent{};
            std::array<double, n> part;
            for (c = 0; c < n_children; ++c)
            {
                restrict_from_child<degree>(children[c], u.data() + (first[c] + 2 * ii) * n, part.data());
                for (std::size_t m = 0; m < n; ++m)
                {
                    parent[m] += part[m];
                }
            }
            double sum = 0.;
            for (c = 0; c < n_children; ++c)
            {
                prolongate<degree>(children[c], parent.data(), part.data());
                const double* child = u.data() + (first[c] + 2 * ii) * n;
                for (std::size_t m = 0; m < n; ++m)
                {
                    sum += (child[m] - part[m]) * (child[m] - part[m]);
                }
            }
            f(ii, std::sqrt(sum / static_cast<double>(n_children)));
        }
    }

    /**
     * Adapts the mesh of a discontinuous Galerkin field to its details, with the strategy of Harten. With L the
     * finest level, the detail of a cell P of level l is significant when it exceeds 2^(l - L) epsilon. Then
     * - the children of P are kept, and so is every cell of their level that touches them, because a structure
     *   moves by at most one cell in a time step;
     * - if the detail also exceeds 2^regularity times this threshold, the children are refined. For a smooth
     *   solution the details decay by 2^(p + 1) per level: a larger one announces a significant detail at the
     *   next level. The regularity defaults to p + 1.
     * The children of the other cells are replaced with their parent, and the mesh is graded.
     */
    template <std::size_t degree, class Field, class... WorkFields>
    class Adapt
    {
      public:

        static constexpr std::size_t dim = Field::dim;

        /// `work` fields get the new mesh but not their values.
        explicit Adapt(Field& u, WorkFields&... work)
            : m_u(u)
            , m_work(work...)
            , m_tag("tag", u.mesh())
        {
            static_assert(Field::mesh_t::config_t::prediction_stencil_radius == 0,
                          "the prolongation reads the parent alone: use a mesh of config samurai::mesh_config<dim, 0>");
        }

        void operator()(double epsilon, std::size_t max_iterations, double regularity = static_cast<double>(degree + 1))
        {
            ScopedTimer timer("mesh adaptation");
            const auto& mesh = m_u.mesh();
            for (std::size_t it = 0; it < std::min(max_iterations, mesh.max_level() - mesh.min_level()); ++it)
            {
                if (!iterate(epsilon, regularity))
                {
                    break;
                }
            }
        }

        /// Adapts the initial condition until the mesh no longer changes.
        void initialize(double epsilon)
        {
            (*this)(epsilon, m_u.mesh().max_level());
        }

      private:

        using mesh_t    = typename Field::mesh_t;
        using mesh_id_t = typename mesh_t::mesh_id_t;
        using tag_t     = ScalarField<mesh_t, std::uint8_t>;

        static constexpr auto keep    = static_cast<std::uint8_t>(CellFlag::keep);
        static constexpr auto coarsen = static_cast<std::uint8_t>(CellFlag::coarsen);
        static constexpr auto refine  = static_cast<std::uint8_t>(CellFlag::refine);

        static auto parents_of_cells(const mesh_t& mesh, std::size_t level)
        {
            return intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::reference][level - 1]).on(level - 1);
        }

        void tag_significant(double epsilon, double regularity)
        {
            const auto& mesh          = m_u.mesh();
            const double refine_ratio = std::pow(2., regularity);
            auto* tag                 = m_tag.data();

            for (std::size_t level = mesh.min_level() + 1; level <= mesh.max_level(); ++level)
            {
                const double threshold = epsilon * std::pow(2., static_cast<double>(level - 1) - static_cast<double>(mesh.max_level()));
                parents_of_cells(mesh, level)(
                    [&](const auto& i, const auto& index)
                    {
                        std::array<std::size_t, std::size_t{1} << dim> first;
                        std::size_t c = 0;
                        detail::for_each_child(mesh,
                                               level - 1,
                                               i,
                                               index,
                                               [&](const auto&, std::size_t first_child)
                                               {
                                                   first[c++] = first_child;
                                               });
                        for_each_detail<degree>(m_u,
                                                level - 1,
                                                i,
                                                index,
                                                [&](std::size_t ii, double value)
                                                {
                                                    std::uint8_t flag = coarsen;
                                                    if (value > threshold)
                                                    {
                                                        flag = keep;
                                                        if (value > refine_ratio * threshold && level < mesh.max_level())
                                                        {
                                                            flag |= refine;
                                                        }
                                                    }
                                                    for (const auto f : first)
                                                    {
                                                        tag[f + 2 * ii] = flag;
                                                    }
                                                });
                    });
            }
            // nothing is coarser than the coarsest level, and no detail is attached to its cells
            for_each_interval(mesh[mesh_id_t::cells][mesh.min_level()],
                              [&](std::size_t, const auto& i, const auto&)
                              {
                                  std::fill(tag + (i.index + i.start), tag + (i.index + i.end), keep);
                              });
        }

        /// Keeps the cells of the level of a significant cell that touch it, and refines the coarser cells
        /// that hold such a position.
        void tag_neighbours()
        {
            const auto& mesh = m_u.mesh();
            auto* tag        = m_tag.data();

            tag_t significant("significant", m_u.mesh());
            significant.fill(0);
            for_each_interval(mesh[mesh_id_t::cells],
                              [&](std::size_t, const auto& i, const auto&)
                              {
                                  for (auto k = i.index + i.start; k < i.index + i.end; ++k)
                                  {
                                      significant.data()[k] = tag[k] & keep;
                                  }
                              });

            for (std::size_t level = mesh.min_level() + 1; level <= mesh.max_level(); ++level)
            {
                // the ghosts learn whether the cell they stand for is significant, on another rank or through a
                // periodic boundary, so that each rank tags its own cells from all their neighbours
                update_tag_subdomains(level, significant, true);
                update_tag_periodic(level, significant);

                const auto& reference = mesh[mesh_id_t::reference][level];
                static_nested_loop<dim, -1, 2>(
                    [&](const auto& shift)
                    {
                        xt::xtensor_fixed<int, xt::xshape<dim>> translation;
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            translation[d] = shift[d];
                        }
                        intersection(reference, translate(reference, translation))(
                            [&](const auto& i, const auto& index)
                            {
                                auto row = index;
                                for (std::size_t d = 0; d + 1 < dim; ++d)
                                {
                                    row[d] -= shift[d + 1];
                                }
                                const auto* from = significant.data() + memory_offset(mesh, {level, i.start - shift[0], row});
                                auto* to         = tag + memory_offset(mesh, {level, i.start, index});
                                for (std::size_t ii = 0; ii < i.size(); ++ii)
                                {
                                    to[ii] |= from[ii];
                                }
                            });
                    });

                auto inside_coarser = intersection(mesh[mesh_id_t::reference][level], mesh[mesh_id_t::cells][level - 1]).on(level);
                inside_coarser(
                    [&](const auto& i, const auto& index)
                    {
                        const std::size_t ghosts = memory_offset(mesh, {level, i.start, index});
                        auto parent_index        = index;
                        for (std::size_t d = 0; d + 1 < dim; ++d)
                        {
                            parent_index[d] = index[d] >> 1;
                        }
                        const std::size_t parents = memory_offset(mesh, {level - 1, i.start >> 1, parent_index});
                        const auto odd            = static_cast<std::size_t>(i.start & 1);
                        for (std::size_t ii = 0; ii < i.size(); ++ii)
                        {
                            if (tag[ghosts + ii] & keep)
                            {
                                tag[parents + (odd + ii) / 2] |= keep | refine;
                            }
                        }
                    });
            }
        }

        /// Returns whether the mesh has changed.
        bool iterate(double epsilon, double regularity)
        {
            auto& mesh = m_u.mesh();
            update_ghosts<degree>(m_u);

            m_tag.resize();
            m_tag.fill(0);
            tag_significant(epsilon, regularity);
            tag_neighbours();

            // siblings are replaced with their parent only when none of them is kept
            for (std::size_t level = mesh.max_level(); level > mesh.min_level(); --level)
            {
                update_tag_periodic(level, m_tag);
                update_tag_subdomains(level, m_tag);
                parents_of_cells(mesh, level).apply_op(maximum(m_tag));
            }

            auto new_cells = update_cell_array_from_tag(mesh[mesh_id_t::cells], m_tag);
            make_graduation(new_cells, mesh);

            bool unchanged = mesh[mesh_id_t::cells] == new_cells;
#ifdef SAMURAI_WITH_MPI
            unchanged = mpi::all_reduce(mpi::communicator(), unchanged, std::logical_and());
#endif
            if (unchanged)
            {
                return false;
            }

            mesh_t new_mesh{new_cells, mesh};
            transfer(new_mesh);
            mesh.swap(new_mesh);
            std::apply(
                [](auto&... work)
                {
                    (work.resize(), ...);
                },
                m_work);
            return true;
        }

        /// The values of u on the cells of `new_mesh`: copied, projected from the old children or prolongated
        /// from the old parent.
        void transfer(mesh_t& new_mesh)
        {
            auto& mesh = m_u.mesh();
            auto new_u = samurai::detail::make_new_field<Field>("new_u", new_mesh);
            for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
            {
                // the ghosts of the old mesh hold the projection of the finer cells, at every level below them
                intersection(mesh[mesh_id_t::reference][level], new_mesh[mesh_id_t::cells][level]).apply_op(copy(new_u, m_u));
                if (level > mesh.min_level())
                {
                    intersection(mesh[mesh_id_t::cells][level], new_mesh[mesh_id_t::cells][level - 1])
                        .on(level - 1)(
                            [&](const auto& i, const auto& index)
                            {
                                detail::project_row<degree>(new_u, m_u, level - 1, i, index);
                            });
                    intersection(new_mesh[mesh_id_t::cells][level], mesh[mesh_id_t::cells][level - 1])
                        .on(level - 1)(
                            [&](const auto& i, const auto& index)
                            {
                                detail::prolongate_row<degree>(new_u, m_u, level - 1, i, index);
                            });
                }
            }
            samurai::swap(m_u, new_u);
        }

        Field& m_u;                        // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
        std::tuple<WorkFields&...> m_work; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
        tag_t m_tag;
    };

    template <std::size_t degree, class Field, class... WorkFields>
        requires dg_field<degree, Field>
    auto make_adapt(Field& u, WorkFields&... work)
    {
        return Adapt<degree, Field, WorkFields...>(u, work...);
    }
}
