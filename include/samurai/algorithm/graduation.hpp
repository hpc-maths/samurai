// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <stdexcept>
#include <string>

#include <xtensor/containers/xtensor.hpp>
#include <xtensor/views/xmasked_view.hpp>

#ifdef SAMURAI_WITH_MPI
#include <boost/serialization/vector.hpp>

#include <boost/mpi.hpp>
#include <boost/mpi/cartesian_communicator.hpp>
namespace mpi = boost::mpi;
#endif

#include "../cell_flag.hpp"
#include "../concepts.hpp"
#include "../level_cell_list.hpp"
#include "../mesh.hpp"
#include "../mpi/neighbour_exchange.hpp"
#include "../mpi/neighbourhood_scope.hpp"
#include "../periodic_directions.hpp"
#include "../static_dispatch.hpp"
#include "../stencil.hpp"
#include "../subset/node.hpp"
#include "../subset/utils.hpp"
#include "../timers.hpp"
#include "utils.hpp"

namespace samurai
{
    ///////////////////////
    // graduate operator //
    ///////////////////////

    template <std::size_t dim, class TInterval>
    class graduate_op : public field_operator_base<dim, TInterval>
    {
      public:

        INIT_OPERATOR(graduate_op)

        template <std::size_t d, class T, class Stencil>
        SAMURAI_INLINE void operator()(Dim<d>, T& tag, const Stencil& s) const
        {
            using namespace xt::placeholders;

            auto tag_func = [&](auto& i_f)
            {
                auto mask = tag(level, i_f - s[0], index - view(s, xt::range(1, _))) & static_cast<std::uint8_t>(CellFlag::refine);
                auto i_c  = i_f >> 1;
                apply_on_masked(tag(level - 1, i_c, index >> 1),
                                mask,
                                [](auto& e)
                                {
                                    e |= static_cast<std::uint8_t>(CellFlag::refine);
                                });

                auto mask2 = tag(level, i_f - s[0], index - view(s, xt::range(1, _))) & static_cast<std::uint8_t>(CellFlag::keep);
                apply_on_masked(tag(level - 1, i_c, index >> 1),
                                mask2,
                                [](auto& e)
                                {
                                    e |= static_cast<std::uint8_t>(CellFlag::keep);
                                });
            };

            if (auto i_even = i.even_elements(); i_even.is_valid())
            {
                tag_func(i_even);
            }

            if (auto i_odd = i.odd_elements(); i_odd.is_valid())
            {
                tag_func(i_odd);
            }
        }
    };

    template <class T, class Stencil>
    SAMURAI_INLINE auto graduate(T& tag, const Stencil& s)
    {
        return make_field_operator_function<graduate_op>(tag, s);
    }

    template <class Tag, class Stencil>
    void graduation(Tag& tag, const Stencil& stencil)
    {
        ScopedTimer timer("mesh graduation");
        auto& mesh      = tag.mesh();
        using mesh_t    = typename Tag::mesh_t;
        using mesh_id_t = typename mesh_t::mesh_id_t;

        std::size_t max_level = mesh.max_level();

        for (std::size_t level = max_level; level > 0; --level)
        {
            /**
             *
             *        |-----|-----| |-----|-----|
             *                                    --------------->
             *                                                             K
             *        |===========|-----------| |===========|-----------|
             */

            auto ghost_subset = intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::reference][level - 1]).on(level - 1);

            ghost_subset.apply_op(tag_to_keep<0>(tag));

            /**
             *                 R                                 K     R     K
             *        |-----|-----|=====|   ---------------> |-----|-----|=====|
             *
             */

            auto subset_2 = intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::cells][level]);

            auto ghost_width = mesh.cfg().graduation_width();
            // A width of 0 means no graduation constraint. Any other width is dispatched to the
            // matching tag_to_keep<N> instantiation; dispatch_static itself throws std::out_of_range
            // if the width exceeds what is instantiated below (tag_to_keep has no inherent limit,
            // this range is just how many candidates we compile in).
            if (ghost_width > 0)
            {
                dispatch_static<1, 9>(ghost_width,
                                      [&](auto static_ghost_width_)
                                      {
                                          subset_2.apply_op(tag_to_keep<static_cast<int>(static_ghost_width_())>(tag, CellFlag::refine));
                                      });
            }

            /**
             *      K     C                          K     K
             *   |-----|-----|   -------------->  |-----|-----|
             *
             *   |-----------|
             *
             */

            auto keep_subset = intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::cells][level]).on(level - 1);
            keep_subset.apply_op(keep_children_together(tag));

            /**
             * Case 1
             * ======
             *                   R     K R     K
             *                |-----|-----|   --------------> |-----|-----| C or
             * K                                                 R
             *   |-----------| |-----------|
             *
             * Case 2
             * ======
             *                   K     K K     K
             *                |-----|-----|   --------------> |-----|-----| C K
             *   |-----------| |-----------|
             *
             */
            assert(stencil.shape()[1] == Tag::dim);
            for (std::size_t i = 0; i < stencil.shape()[0]; ++i)
            {
                auto s      = xt::view(stencil, i);
                auto subset = intersection(translate(mesh[mesh_id_t::cells][level], s), mesh[mesh_id_t::cells][level - 1]).on(level);
                subset.apply_op(graduate(tag, s));
            }
        }
    }

    template <class Mesh, std::size_t neighbourhood_width = 1>
    bool is_graduated(const Mesh& mesh, const Stencil<1 + 2 * Mesh::dim * neighbourhood_width, Mesh::dim> stencil = star_stencil<Mesh::dim>())
    {
        bool cond = true;

        std::size_t min_level = mesh.min_level();
        std::size_t max_level = mesh.max_level();

        for (std::size_t level = min_level + 2; level <= max_level; ++level)
        {
            for (std::size_t level_below = min_level; level_below < level - 1; ++level_below)
            {
                for (std::size_t is = 0; is < stencil.shape()[0]; ++is)
                {
                    auto s   = xt::view(stencil, is);
                    auto set = intersection(translate(mesh[level], s), mesh[level_below]).on(level_below);
                    set(
                        [&cond](const auto&, const auto&)
                        {
                            cond = false;
                        });
                    if (!cond)
                    {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Exchange a SINGLE level-array with the MPI neighbours (one message per neighbour),
    // returning their level-arrays. Used by the single-pass graduation to share, at each
    // level of its top-down sweep, only that level's cells - instead of serializing the
    // whole multi-level mesh. The message tag is the level so the per-level exchanges
    // (issued in lock-step across ranks) never cross.
    //
    // The scope tells which neighbours take part and what they are sent (see NeighbourhoodScope):
    // with a restricted scope, a neighbour that is not near at `level` exchanges nothing, and its
    // level array is empty. `level` is that of the cells, which the tag is not always (see the
    // boundary contiguity of graded_closure_single_pass).
    template <size_t dim, typename TInterval, class MeshType>
    std::vector<LevelCellArray<dim, TInterval>>
    exchange_level_mpi([[maybe_unused]] const LevelCellArray<dim, TInterval>& lca,
                       [[maybe_unused]] const std::vector<MPI_Subdomain<MeshType>>& mpi_neighbourhood,
                       [[maybe_unused]] const int tag,
                       [[maybe_unused]] const std::size_t level,
                       [[maybe_unused]] const NeighbourhoodScope<dim>& scope)
    {
        using lca_t = LevelCellArray<dim, TInterval>;
        std::vector<lca_t> neighbour_levels(mpi_neighbourhood.size());
#ifdef SAMURAI_WITH_MPI
        if (mpi_neighbourhood.empty())
        {
            return neighbour_levels;
        }
        // Both ranks of a pair decide from the same boxes, so that they agree on who talks to whom.
        std::vector<bool> exchanged(mpi_neighbourhood.size(), true);
        for (std::size_t k = 0; k < mpi_neighbourhood.size(); ++k)
        {
            exchanged[k] = scope.exchanges_with(mpi_neighbourhood[k].boxes, level);
            if (!exchanged[k])
            {
                neighbour_levels[k] = lca_t(lca.level(), lca.origin_point(), lca.scaling_factor());
            }
        }

        detail::exchange_with_neighbours(
            detail::world_neighbour_exchange_context(),
            mpi_neighbourhood,
            detail::NeighbourMessageTag::fixed(tag),
            [&](std::size_t k)
            {
                return exchanged[k];
            },
            [&](auto& oa, std::size_t k)
            {
                if (scope.is_restricted())
                {
                    oa << scope.cut_for(lca, mpi_neighbourhood[k].boxes, level);
                }
                else
                {
                    oa << lca;
                }
            },
            [&](auto& ia, std::size_t k)
            {
                ia >> neighbour_levels[k];
            });
#endif // SAMURAI_WITH_MPI
        return neighbour_levels;
    }

    // Boundary-contiguity cells folded into the single-pass graduation (see
    // graded_closure_single_pass). The helpers are PURE functions of the graded level-l cells
    // they are given, those of this rank and of its neighbours: the result is INDEPENDENT of
    // how the MPI partition splits them between ranks (the caller then clips the result to the
    // local coverage to keep only the cells it owns). This is the single-pass analogue of
    // list_interval_to_refine_for_contiguous_boundary_cells.

    namespace detail
    {
        // The union of the cells of `parts`, with the level, the origin point and the scaling factor of
        // `metadata_source`, whose cells are not part of the union.
        // It is built in one cell list: uniting the arrays one after the other copies the cells united so
        // far once per array, which is slow for a rank with hundreds of neighbours. The intervals are
        // not sorted first: that only pays off when most of the parts have cells in the same rows.
        template <size_t dim, typename TInterval>
        LevelCellArray<dim, TInterval>
        merge_cells(const std::vector<LevelCellArray<dim, TInterval>>& parts, const LevelCellArray<dim, TInterval>& metadata_source)
        {
            LevelCellList<dim, TInterval> cells(metadata_source.level(), metadata_source.origin_point(), metadata_source.scaling_factor());
            for (const auto& part : parts)
            {
                for_each_interval(part,
                                  [&](std::size_t, const auto& interval, const auto& index)
                                  {
                                      cells[index].add_interval(interval);
                                  });
            }
            return {cells};
        }

        // Case 1 (jump l -> l-1): the level-l cells sitting on each non-periodic physical face,
        // thickened n_contig cells inward (fine-cell units) so a coarser cell's wide stencil
        // never reaches past the domain. Returns the level-l cells to add.
        template <size_t dim, typename TInterval>
        LevelCellArray<dim, TInterval> boundary_case1_cells(size_t l,
                                                            int n_contig,
                                                            const CellArray<dim, TInterval>& domain,
                                                            const std::array<bool, dim>& is_periodic,
                                                            const LevelCellArray<dim, TInterval>& fine_l)
        {
            using lca_t = LevelCellArray<dim, TInterval>;
            lca_t extra;
            bool have = false;
            for_each_cartesian_direction<dim>(
                [&](const auto dir, const auto& t)
                {
                    if (is_periodic[dir])
                    {
                        return;
                    }
                    const lca_t boundary_cells(difference(fine_l, translate(domain[l], -t)));
                    for (int i = 2; i <= n_contig; i += 2)
                    {
                        lca_t inside(intersection(translate(boundary_cells, -i * t), domain[l]));
                        extra = have ? lca_t(union_(extra, inside)) : std::move(inside);
                        have  = true;
                    }
                });
            return extra;
        }

        // Case 2 (jump l-1 -> l, max_stencil_radius > 2): a coarse (l-1) face cell with a fine
        // cell within (radius-1) COARSE cells inward is refined to level l, pulling the fine
        // level out to the physical boundary. Expressed at l-1 (coarse domain face from the
        // pyramid + fine cells projected down) because the distance unit is the coarse cell.
        // Returns the level-l cells to add.
        template <size_t dim, typename TInterval>
        LevelCellArray<dim, TInterval> boundary_case2_cells(size_t l,
                                                            int max_stencil_radius,
                                                            const CellArray<dim, TInterval>& domain,
                                                            const std::array<bool, dim>& is_periodic,
                                                            const LevelCellArray<dim, TInterval>& fine_l)
        {
            using lca_t = LevelCellArray<dim, TInterval>;
            lca_t extra;
            bool have = false;
            assert(max_stencil_radius > 2 && l > 0);
            const size_t lc = l - 1;
            const lca_t fine_on_c(self(fine_l).on(lc));
            for_each_cartesian_direction<dim>(
                [&](const auto dir, const auto& t)
                {
                    if (is_periodic[dir])
                    {
                        return;
                    }
                    const lca_t face_coarse(difference(domain[lc], translate(domain[lc], -t)));
                    for (int i = 1; i < max_stencil_radius; ++i)
                    {
                        lca_t ref(self(lca_t(intersection(face_coarse, translate(fine_on_c, i * t)))).on(l));
                        extra = have ? lca_t(union_(extra, ref)) : std::move(ref);
                        have  = true;
                    }
                });
            return extra;
        }
    }

    /// Cells of level l to add along the physical faces so that the stencil of a cell of level l - 1 does
    /// not reach past the domain, where the level jumps from l to l - 1 next to a face.
    ///
    /// @param l            the level of the fine cells and of the result
    /// @param n_contig     the thickness to reach from the face inward, in cells of level l
    /// @param domain       the cells of the whole domain, at level l at least
    /// @param is_periodic  the periodic directions: they have no physical face
    /// @param fine_sources the graded cells of level l, in any number of arrays (e.g. this rank and its
    ///                     neighbours); only their union matters
    /// @return the cells of the domain 2, 4, ... and at most n_contig cells inward from the fine cells that
    ///         touch a face: one cell per group of siblings along the normal, to be completed by the caller
    template <size_t dim, typename TInterval>
    LevelCellArray<dim, TInterval> boundary_case1_cells(size_t l,
                                                        int n_contig,
                                                        const CellArray<dim, TInterval>& domain,
                                                        const std::array<bool, dim>& is_periodic,
                                                        const std::vector<LevelCellArray<dim, TInterval>>& fine_sources)
    {
        if (fine_sources.size() == 1)
        {
            return detail::boundary_case1_cells(l, n_contig, domain, is_periodic, fine_sources.front());
        }
        return detail::boundary_case1_cells(l, n_contig, domain, is_periodic, detail::merge_cells(fine_sources, domain[l]));
    }

    /// Cells of level l to add on the physical faces where the level jumps from l - 1 to l near a face: a
    /// cell of level l - 1 on a face is refined when there is a fine cell less than max_stencil_radius
    /// cells of level l - 1 inward.
    ///
    /// @param l                  the level of the fine cells and of the result
    /// @param max_stencil_radius the largest radius of the stencils of the scheme
    /// @param domain             the cells of the whole domain, at levels l - 1 and l at least
    /// @param is_periodic        the periodic directions: they have no physical face
    /// @param fine_sources       the graded cells of level l, in any number of arrays (e.g. this rank and
    ///                           its neighbours); only their union matters
    /// @return the children, of level l, of the cells to refine; empty if max_stencil_radius <= 2 or l == 0
    template <size_t dim, typename TInterval>
    LevelCellArray<dim, TInterval> boundary_case2_cells(size_t l,
                                                        int max_stencil_radius,
                                                        const CellArray<dim, TInterval>& domain,
                                                        const std::array<bool, dim>& is_periodic,
                                                        const std::vector<LevelCellArray<dim, TInterval>>& fine_sources)
    {
        if (max_stencil_radius <= 2 || l == 0)
        {
            return {};
        }
        if (fine_sources.size() == 1)
        {
            return detail::boundary_case2_cells(l, max_stencil_radius, domain, is_periodic, fine_sources.front());
        }
        return detail::boundary_case2_cells(l, max_stencil_radius, domain, is_periodic, detail::merge_cells(fine_sources, domain[l]));
    }

    // if add the intervals in add_m_interval
    // if dim = 2 then add_m_interval stores the y coord
    // if dim > 2 then add_intercal contains the 'inner_stencil' i.e. the coordinates y+s_x, z+s_z, etc.
    // add_m_idx contains an array of indexes starting from 0 to add_m_interval.size()-1
    // lca_add_m is the destination
    template <size_t dim, typename TInterval, typename TCoord>
    void add_list_of_interval_back(const std::vector<TInterval>& intervals,  // in
                                   const TCoord& yz,                         // in, only used when dim == 2
                                   const std::vector<TCoord>& inner_stencil, // in
                                   std::vector<size_t>& idx,                 // inout
                                   LevelCellArray<dim, TInterval>& lca)      // out
    {
        assert(dim > 1); // cannot be static as the function will be defined (but not called) when dim=1
        if constexpr (dim > 2)
        {
            std::stable_sort(idx.begin(),
                             idx.end(),
                             [&inner_stencil](const size_t lhs_idx, const size_t rhs_idx) -> bool
                             {
                                 const auto& lhs = inner_stencil[lhs_idx];
                                 const auto& rhs = inner_stencil[rhs_idx];
                                 for (size_t i = dim - 2; i != 0; --i)
                                 {
                                     if (lhs[i] < rhs[i])
                                     {
                                         return true;
                                     }
                                     else if (lhs[i] > rhs[i])
                                     {
                                         return false;
                                     }
                                 }
                                 return lhs[0] < rhs[0];
                             });
        }
        TCoord outer_stencil = xt::xscalar(0);
        for (outer_stencil[dim - 2] = 0; outer_stencil[dim - 2] != 2; ++outer_stencil[dim - 2])
        {
            if constexpr (dim == 2)
            {
                for (size_t i = 0; i < intervals.size(); ++i)
                {
                    lca.add_interval_back(intervals[i], yz + outer_stencil);
                }
            }
            else
            {
                for (const size_t& i : idx)
                {
                    lca.add_interval_back(intervals[i], inner_stencil[i] + outer_stencil);
                }
            }
        } // end for
    }

    // Single-pass graded closure (no MPI neighbour, no periodicity, no boundary
    // contiguity - interior grading only). One top-down sweep, no fixed-point.
    //
    // F[l] = the region required at level >= l, as whole level-l cells, built from the
    // finest level down:
    //   F[max] = ca[max]
    //   F[l]   = ( ca[l] UNION expand(F[l+1].on(l), grad_width) ) rounded up to whole
    //            level-(l-1) parents
    // The rounding enforces samurai's complete-tree invariant: a cell of level l exists
    // iff its (l-1) parent is refined, which forces ALL that parent's children to level
    // >= l. So a coarse cell touched by grading is refined IN FULL - never partially,
    // which is what would leave a hole. A cell sits at exactly level l where it is
    // required at l but not at l+1:
    //   graded[l] = F[l] \ F[l+1].on(l)
    // Single-pass graded closure - interior grading only, one top-down sweep, no
    // fixed-point.
    //
    // F[l] = the region required at level >= l, as whole level-l cells, built from the
    // finest level down:
    //   F[max] = ca[max]
    //   F[l]   = ( ca[l] UNION expand( (F[l+1] U neighbours' F[l+1]).on(l), grad_width) )
    //            rounded up to whole level-(l-1) parents, clipped to the mesh coverage
    // Rounding to whole parents enforces samurai's complete-tree invariant (a coarse
    // cell touched by grading is refined IN FULL, never partially - which would leave a
    // hole). A cell sits at exactly level l where it is required at l but not at l+1:
    //   graded[l] = F[l] \ F[l+1].on(l)
    //
    // MPI: the sweep is synchronised across ranks over the GLOBAL level range (one tiny
    // all_reduce of the level bounds, once - not per iteration), and at each level only
    // that level's F is exchanged with the neighbours (exchange_level_mpi) - so a cascade
    // crossing a partition boundary is captured, without the whole-mesh exchange the
    // fixed-point loop does per iteration.
    // FoldBoundary is a COMPILE-TIME switch: when false the whole boundary-contiguity
    // machinery is `if constexpr`-eliminated, so the interior-only sweep (the common
    // max_stencil_radius == 1 case) pays exactly zero for it. make_graduation picks the
    // <false> instantiation for radius <= 1, so that case is byte-for-byte the interior sweep.
    //
    // domain_extent() returns the number of cells of the domain at its finest level along each
    // direction. It is only called with a periodic direction, once the level range is known to
    // need a grading: computing it may scan the whole (global) domain.
    template <std::size_t dim, class TInterval, size_t max_size, class MeshType, bool FoldBoundary = false, class DomainExtent>
    void graded_closure_single_pass(CellArray<dim, TInterval, max_size>& ca,
                                    const CellArray<dim, TInterval, max_size>& domain,
                                    const DomainExtent& domain_extent,
                                    const std::array<bool, dim>& is_periodic,
                                    const size_t grad_width,
                                    [[maybe_unused]] const std::vector<MPI_Subdomain<MeshType>>& mpi_neighbourhood,
                                    [[maybe_unused]] const int max_stencil_radius,
                                    [[maybe_unused]] const NeighbourhoodScope<dim>& scope)
    {
        using ca_type = CellArray<dim, TInterval, max_size>;
        using lca_t   = typename ca_type::lca_type;

        const bool has_neighbour = !mpi_neighbourhood.empty();

        size_t max_level = ca.max_level();
        size_t min_level = ca.min_level();
#ifdef SAMURAI_WITH_MPI
        // Sweep over the GLOBAL level range so every rank issues the same per-level
        // exchanges in lock-step (an empty rank still participates with empty level
        // arrays). One tiny all_reduce (two ints) gives the TIGHT global range: this is
        // cheaper than the alternative of using the domain's full 0..max_level range,
        // which would make every rank exchange several empty coarse levels (extra
        // latency-bound messages per call). The two bounds go through one collective: the
        // maximum of the highest level and of the opposite of the lowest. Gated on
        // world.size() (identical on every rank) so a neighbour-less rank still joins the
        // collective and does not deadlock.
        {
            mpi::communicator world;
            if (world.size() > 1)
            {
                const std::array<long long, 2> local{static_cast<long long>(max_level), -static_cast<long long>(min_level)};
                std::array<long long, 2> global{};
                mpi::all_reduce(world, local.data(), 2, global.data(), mpi::maximum<long long>());
                max_level = static_cast<size_t>(global[0]);
                min_level = static_cast<size_t>(-global[1]);
            }
        }
#endif
        if (max_level <= min_level)
        {
            return; // a single level is always graded
        }
        const int w = static_cast<int>(grad_width);

        const bool any_periodic = std::any_of(is_periodic.begin(),
                                              is_periodic.end(),
                                              [](bool b)
                                              {
                                                  return b;
                                              });

        const std::array<int, dim> nb_cells_finest_level = any_periodic ? domain_extent() : std::array<int, dim>{};

        // Graduation only ever refines EXISTING cells, so every F[l] must be clipped to
        // the mesh coverage - otherwise the grading expansion would spill cells outside
        // the mesh. Without neighbours the mesh fills its domain, so the precomputed
        // domain pyramid domain[l] IS that coverage (cheap). With neighbours the local
        // mesh is only a subdomain, so we must clip to the LOCAL coverage (its own cells)
        // - clipping to the global domain would let a rank claim cells it does not own.
        const bool has_domain   = !domain.empty();
        const bool use_coverage = has_neighbour || !has_domain;
        lca_t coverage;
        if (use_coverage)
        {
            // Built from the coarsest level up: what the coarser levels cover is brought one level
            // up at a time, so that a level costs its own rows rather than those of the finest one.
            const size_t first_level = ca.min_level();
            for (size_t l = first_level; l <= ca.max_level(); ++l)
            {
                coverage = l == first_level ? ca[l] : lca_t(union_(ca[l], self(coverage).on(l)));
            }
        }
        const auto clip_to_coverage = [&](lca_t&& x, size_t l) -> lca_t
        {
            return use_coverage ? lca_t(intersection(x, self(coverage).on(l))) : lca_t(intersection(x, domain[l]));
        };

        std::array<lca_t, max_size> F;
        std::array<std::vector<lca_t>, max_size> neighbour_F;

        // Without a non-periodic direction the domain has no face: the boundary contiguity has nothing to do.
        [[maybe_unused]] const bool no_face = std::all_of(is_periodic.begin(),
                                                          is_periodic.end(),
                                                          [](bool b)
                                                          {
                                                              return b;
                                                          });

        // Settle the level l of the sweep: F[l] is complete, and the neighbours' F[l] are known.
        //
        // Fold the boundary contiguity into the sweep at level l. The ENTIRE body is behind
        // `if constexpr (FoldBoundary)`, so for the interior-only instantiation (radius <= 1)
        // there is nothing but the exchange of F[l] - the common case pays zero for the
        // boundary machinery.
        //
        // When folding: case 2 runs FIRST (it can add boundary cells), then case 1 runs on
        // the UPDATED level-l cells, so it thickens the run case 2 just created - the
        // boundary->boundary feedback the looped algorithm needs a whole re-grade turn for.
        // Case 1 only ever adds cells inward (never new face cells), so a single case2 ->
        // case1 order converges with no within-level iteration. The driving level-l cells are
        // taken from THIS rank AND every neighbour (per-level graded-cell exchange, tags
        // disjoint from the F[l] exchange and from each other), so the result is independent
        // of the MPI partition.
        const auto settle_level = [&](size_t l)
        {
            if constexpr (FoldBoundary)
            {
                // Case-1 inward thickness (fine cells) forced along a physical face, as the max of two
                // lower bounds (see PR hpc-maths/samurai#320 for figures):
                //  - 2*(R-2): to keep a coarse (l-1) cell's radius-R stencil inside the domain we need R
                //    contiguous l-1 cells; one is the exterior ghost carrying the projected B.C. and one is
                //    the boundary cell itself, so only R-2 must be backed by real cells inward -> 2*(R-2)
                //    fine cells (one l-1 cell = 2 level-l cells).
                //  - R: the fine level's own stencil still needs R contiguous cells at the boundary; for
                //    small R (2, 3) the 2*(R-2) term collapses to 0/2, so this floor takes over.
                // The two terms cross at R=4; below it R wins, above it 2*(R-2) (slope 2R-4) wins.
                const int n_contig = std::max(max_stencil_radius, 2 * (max_stencil_radius - 2));
                if (max_stencil_radius <= 1 || domain.empty() || n_contig <= 1 || no_face)
                {
                    if (has_neighbour)
                    {
                        neighbour_F[l] = exchange_level_mpi(F[l], mpi_neighbourhood, static_cast<int>(l), l, scope);
                    }
                    return;
                }
                // The actual level-l cells (F[l] also carries everything required finer).
                const auto graded_level = [&](size_t ll) -> lca_t
                {
                    return (ll < max_level) ? lca_t(difference(F[ll], self(F[ll + 1]).on(ll))) : F[ll];
                };
                const auto exchange_graded_level = [&](const lca_t& graded_l, size_t ll, int phase) -> std::vector<lca_t>
                {
                    if (!has_neighbour)
                    {
                        return {};
                    }
                    return exchange_level_mpi(graded_l,
                                              mpi_neighbourhood,
                                              static_cast<int>(max_size * static_cast<std::size_t>(1 + phase) + ll),
                                              ll,
                                              scope);
                };
                const auto grow_F = [&](size_t ll, lca_t&& piece)
                {
                    if (piece.empty())
                    {
                        // Rounding up and clipping again would not change F[ll]: below the finest level it
                        // is already rounded and clipped, and at the finest level the siblings of a cell
                        // of the coverage are cells of ca[ll].
                        return;
                    }
                    lca_t req(union_(F[ll], piece));
                    F[ll] = (ll > min_level) ? clip_to_coverage(lca_t(self(req).on(ll - 1).on(ll)), ll)
                                             : clip_to_coverage(std::move(req), ll);
                };
                // The cells of this rank are moved, neither copied nor rebuilt, when the neighbours have none.
                const auto with_neighbours = [](lca_t&& my_fine, const std::vector<lca_t>& nbr_fine) -> lca_t
                {
                    const lca_t merged = detail::merge_cells(nbr_fine, my_fine);
                    return merged.empty() ? std::move(my_fine) : lca_t(union_(my_fine, merged));
                };

                // Radius 2: no case 2, so the cells that drive the boundary are those of the neighbours
                // at level l alone, and the exchange of F[l] gives them: a neighbour's level-l cells are
                // its F[l] without what it requires finer, which is the projection of its F[l + 1]
                // that this rank holds from the level above. One exchange and one collective per turn,
                // where the exchange of the level-l cells and that of F[l] after the last turn are two.
                // The last turn changes F[l] on no rank: what it received is the final F[l] of the
                // neighbours.
                if (max_stencil_radius == 2)
                {
#ifdef SAMURAI_WITH_MPI
                    mpi::communicator world_;
#endif
                    while (true)
                    {
                        std::vector<lca_t> exchanged;
                        if (has_neighbour)
                        {
                            exchanged = exchange_level_mpi(F[l], mpi_neighbourhood, static_cast<int>(l), l, scope);
                        }
                        std::vector<lca_t> nbr_fine;
                        nbr_fine.reserve(exchanged.size());
                        for (std::size_t k = 0; k < exchanged.size(); ++k)
                        {
                            nbr_fine.push_back(l < max_level ? lca_t(difference(exchanged[k], self(neighbour_F[l + 1][k]).on(l)))
                                                             : exchanged[k]);
                        }
                        const lca_t before = F[l];
                        grow_F(l, detail::boundary_case1_cells(l, n_contig, domain, is_periodic, with_neighbours(graded_level(l), nbr_fine)));
                        const bool changed     = !(F[l] == before);
                        bool changed_somewhere = changed;
#ifdef SAMURAI_WITH_MPI
                        if (world_.size() > 1)
                        {
                            changed_somewhere = mpi::all_reduce(world_, changed, std::logical_or());
                        }
#endif
                        if (!changed_somewhere)
                        {
                            neighbour_F[l] = std::move(exchanged);
                            return;
                        }
                    }
                }

                // Corner coupling: extending the run along one boundary face can create
                // cells that sit on a PERPENDICULAR face, which then need their own boundary
                // extension. Repeat case2+case1 until F[l] stops growing (bounded, local to
                // the corner region). Under MPI the continuation is agreed with one small
                // all_reduce per turn so every rank runs the same number of exchange turns
                // (a data-dependent local count would desynchronise the collective).
#ifdef SAMURAI_WITH_MPI
                mpi::communicator world;
#endif
                bool changed = true;
                while (
#ifdef SAMURAI_WITH_MPI
                    world.size() > 1 ? mpi::all_reduce(world, changed, std::logical_or()) : changed
#else
                    changed
#endif
                )
                {
                    const lca_t before = F[l];
                    lca_t g            = graded_level(l);
                    if (max_stencil_radius > 2 && l > 0)
                    {
                        const auto nbr_fine = exchange_graded_level(g, l, 0);
                        grow_F(
                            l,
                            detail::boundary_case2_cells(l, max_stencil_radius, domain, is_periodic, with_neighbours(std::move(g), nbr_fine)));
                        g = graded_level(l); // refresh: case 1 must see the cells case 2 just added
                    }
                    const auto nbr_fine = exchange_graded_level(g, l, 1);
                    grow_F(l, detail::boundary_case1_cells(l, n_contig, domain, is_periodic, with_neighbours(std::move(g), nbr_fine)));
                    changed = !(F[l] == before);
                }
            }
            if (has_neighbour)
            {
                neighbour_F[l] = exchange_level_mpi(F[l], mpi_neighbourhood, static_cast<int>(l), l, scope);
            }
        };

        F[max_level] = ca[max_level];
        settle_level(max_level);
        for (size_t l = max_level; l-- > min_level;)
        {
            // Finer requirement driving grading at level l: this rank's F[l+1] plus the
            // neighbours' F[l+1] (so a cascade from a neighbour reaches across the shared
            // boundary). The neighbour cells outside this subdomain are removed by the
            // coverage clip below; those within grad_width of the boundary force the local
            // boundary cells.
            // What the neighbours require finer is united apart, as it is small when F[l + 1] is not,
            // and then once with F[l + 1]; most often they require nothing and F[l + 1] is not copied.
            const lca_t neighbours_finer = detail::merge_cells(neighbour_F[l + 1], F[l + 1]);
            lca_t finer_with_neighbours;
            if (!neighbours_finer.empty())
            {
                finer_with_neighbours = lca_t(union_(F[l + 1], neighbours_finer));
            }
            const lca_t& finer = neighbours_finer.empty() ? F[l + 1] : finer_with_neighbours;

            lca_t expanded(nestedExpand(self(finer).on(l), w));
            // Periodicity: a finer cell near a periodic boundary must also force
            // refinement near the opposite boundary (wrapped copies of the buffer). The
            // directions are taken one after the other: the images of the images are
            // those through an edge or a corner.
            if (any_periodic)
            {
                const int delta = int(domain.max_level()) - int(l);
                for (std::size_t d = 0; d < dim; ++d)
                {
                    if (is_periodic[d])
                    {
                        DirectionVector<dim> backward;
                        DirectionVector<dim> forward;
                        backward.fill(0);
                        forward.fill(0);
                        backward[d] = detail::start_shift_neg(-nb_cells_finest_level[d], delta);
                        forward[d]  = detail::start_shift_neg(nb_cells_finest_level[d], delta);
                        expanded    = lca_t(union_(expanded, translate(expanded, backward), translate(expanded, forward)));
                    }
                }
            }
            lca_t req(union_(ca[l], expanded));
            // Round up to whole (l-1) parents (complete-tree invariant) then clip.
            F[l] = (l > min_level) ? clip_to_coverage(lca_t(self(req).on(l - 1).on(l)), l) : clip_to_coverage(std::move(req), l);
            settle_level(l);
        }

        ca_type graded_ca;
        const auto collect = [&](size_t l)
        {
            return [&, l](const auto& x_interval, const auto& yz)
            {
                graded_ca[l].add_interval_back(x_interval, yz);
            };
        };
        graded_ca[max_level] = F[max_level];
        for (size_t l = min_level; l < max_level; ++l)
        {
            difference(F[l], self(F[l + 1]).on(l))(collect(l));
        }
        graded_ca.set_origin_point(ca.origin_point());
        graded_ca.set_scaling_factor(ca.scaling_factor());
        std::swap(ca, graded_ca);
    }

    namespace detail
    {
        template <std::size_t dim, class TInterval, class MeshType, size_t max_size, class DomainExtent>
        size_t make_graduation(CellArray<dim, TInterval, max_size>& ca,
                               const CellArray<dim, TInterval, max_size>& domain,
                               const DomainExtent& domain_extent,
                               const std::vector<MPI_Subdomain<MeshType>>& mpi_neighbourhood,
                               const std::array<bool, dim>& is_periodic,
                               const size_t grad_width,
                               const int max_stencil_radius,
                               const NeighbourhoodScope<dim>& scope)
        {
            ScopedTimer timer("make_graduation");
            const long long needed = 2 * (static_cast<long long>(grad_width) + 1);
            if (scope.is_restricted() && scope.margin() < needed)
            {
                throw std::invalid_argument("make_graduation: a margin of " + std::to_string(scope.margin())
                                            + " cells does not cover a graduation of width " + std::to_string(grad_width) + ", which needs "
                                            + std::to_string(needed));
            }
            if (max_stencil_radius <= 1)
            {
                graded_closure_single_pass<dim, TInterval, max_size, MeshType, false>(ca,
                                                                                      domain,
                                                                                      domain_extent,
                                                                                      is_periodic,
                                                                                      grad_width,
                                                                                      mpi_neighbourhood,
                                                                                      max_stencil_radius,
                                                                                      scope);
            }
            else
            {
                graded_closure_single_pass<dim, TInterval, max_size, MeshType, true>(ca,
                                                                                     domain,
                                                                                     domain_extent,
                                                                                     is_periodic,
                                                                                     grad_width,
                                                                                     mpi_neighbourhood,
                                                                                     max_stencil_radius,
                                                                                     scope);
            }
            return 1;
        }
    }

    // Graduate `ca` in a SINGLE top-down sweep: interior 2:1 grading AND boundary contiguity
    // are folded into one pass (no outer fixed-point loop). At each level the boundary run is
    // extended BEFORE the next coarser level is graded, so the boundary->interior feedback is
    // captured within the same pass (see graded_closure_single_pass / settle_level). Both
    // boundary cases are handled - case 1 (jump l -> l-1, thicken the run inward) and case 2
    // (max_stencil_radius > 2, jump l-1 -> l, pull the fine level out to the boundary) - and
    // under MPI the boundary cells are gathered from the neighbours so the graded mesh is
    // independent of the partition. Returns 1 (the sweep is not iterative).
    //
    // Radius <= 1 (no boundary contiguity to enforce) dispatches to the <FoldBoundary=false>
    // instantiation: the plain interior sweep, with none of the boundary machinery compiled in.
    //
    // With a periodic direction, this overload scans the finest level of `domain` for its
    // extent: the overload taking a mesh reads it from the mesh instead.
    template <std::size_t dim, class TInterval, class MeshType, size_t max_size>
    size_t make_graduation(CellArray<dim, TInterval, max_size>& ca,
                           const CellArray<dim, TInterval, max_size>& domain,
                           const std::vector<MPI_Subdomain<MeshType>>& mpi_neighbourhood,
                           const std::array<bool, dim>& is_periodic,
                           const size_t grad_width      = 1,
                           const int max_stencil_radius = 1, // half of width of the numerical scheme's stencil.
                           // The neighbours to exchange with and what they are sent (see exchange_level_mpi):
                           // by default every neighbour and whole levels. A restricted scope needs a margin of at
                           // least 2 (grad_width + 1) cells, the reach of the grading of a cell.
                           const NeighbourhoodScope<dim>& scope = NeighbourhoodScope<dim>::full())
    {
        const auto domain_extent = [&]()
        {
            const auto& finest = domain[domain.max_level()];
            const auto min     = finest.min_indices();
            const auto max     = finest.max_indices();
            std::array<int, dim> extent{};
            for (std::size_t d = 0; d < dim; ++d)
            {
                extent[d] = max[d] - min[d];
            }
            return extent;
        };
        return detail::make_graduation(ca, domain, domain_extent, mpi_neighbourhood, is_periodic, grad_width, max_stencil_radius, scope);
    }

    /// Grade `ca` in place on the domain of `mesh`, with the MPI neighbourhood, periodicity,
    /// graduation width, max stencil radius and neighbourhood scope of `mesh`: the overload
    /// taking a domain pyramid, with these arguments, except that the extent of the domain
    /// along the periodic directions comes from the mesh (see Mesh_base::domain_min_indices())
    /// instead of a scan of the domain, which is global under MPI. Prefer it when a mesh is
    /// available. Under MPI, every rank must call it.
    template <std::size_t dim, class TInterval, size_t max_size, class Mesh>
        requires requires(const Mesh& mesh) { mesh.domain_pyramid(); }
    size_t make_graduation(CellArray<dim, TInterval, max_size>& ca, const Mesh& mesh)
    {
        const auto domain_extent = [&]()
        {
            const auto min = mesh.domain_min_indices();
            const auto max = mesh.domain_max_indices();
            std::array<int, dim> extent{};
            for (std::size_t d = 0; d < dim; ++d)
            {
                extent[d] = max[d] - min[d];
            }
            return extent;
        };
        return detail::make_graduation(ca,
                                       mesh.domain_pyramid(),
                                       domain_extent,
                                       mesh.mpi_neighbourhood(),
                                       mesh.periodicity(),
                                       mesh.graduation_width(),
                                       mesh.max_stencil_radius(),
                                       mesh.neighbourhood_scope());
    }

    template <std::size_t dim, class TInterval, size_t max_size>
    size_t make_graduation(CellArray<dim, TInterval, max_size>& ca, const size_t grad_width = 1)
    {
        struct DummyMesh
        {
        };

        std::vector<MPI_Subdomain<DummyMesh>> mpi_neighbourhood;
        std::array<bool, dim> is_periodic;
        CellArray<dim, TInterval, max_size> domain;

        is_periodic.fill(false);
        return make_graduation(ca, domain, mpi_neighbourhood, is_periodic, grad_width);
    }

    /// The cells the tags add to and remove from a CellArray (update_cell_array_from_tag).
    template <class CA>
    struct TagChanges
    {
        CA add_m;    ///< the parents of the cells to coarsen, one level down
        CA remove_m; ///< the cells to coarsen
        CA add_p;    ///< the children of the cells to refine, one level up
        CA remove_p; ///< the cells to refine
    };

    /// The cells to add and to remove to apply the tags of the cells of old_ca: a cell tagged refine below the
    /// max level is replaced by its children, a cell tagged coarsen and not keep above the min level by its parent.
    template <std::size_t dim, class TInterval, size_t max_size, class Tag>
    TagChanges<CellArray<dim, TInterval, max_size>> cells_changed_by_tag(const CellArray<dim, TInterval, max_size>& old_ca, const Tag& tag)
    {
        using size_type        = unsigned int;
        using value_t          = typename TInterval::value_t;
        using unsigned_value_t = typename std::make_unsigned_t<value_t>;
        using ca_type          = CellArray<dim, TInterval, max_size>;
        using coord_type       = typename ca_type::lca_type::coord_type;

        const auto& mesh = tag.mesh();

        // On an empty (sub)mesh min_level() returns max_size + 1 and max_level()
        // returns 0, so start_level > end_level: the half-open `<` test then runs
        // zero iterations instead of walking off the level array (a `!=` test
        // would overflow past max_size and segfault). An empty rank -- e.g. right
        // after load balancing concentrates every cell elsewhere -- must adapt to
        // an empty cell array, not crash.
        const size_t start_level = old_ca.min_level();
        const size_t end_level   = old_ca.max_level() + 1;

        // create the ensemble of cells to coarsen
        TagChanges<ca_type> changes;
        auto& ca_add_m    = changes.add_m;
        auto& ca_remove_m = changes.remove_m;
        auto& ca_add_p    = changes.add_p;
        auto& ca_remove_p = changes.remove_p;

        std::vector<TInterval> add_p_interval;
        std::vector<coord_type> add_p_inner_stencil;
        std::vector<size_t> add_p_idx;

        for (size_t level = start_level; level < end_level; ++level)
        {
            const auto begin = old_ca[level].cbegin();
            const auto end   = old_ca[level].cend();
            for (auto it = begin; it != end; ++it)
            {
                const auto& x_interval = *it;
                const auto& yz         = it.index();
                const bool is_yz_even  = dim == 1 or xt::all(xt::equal(yz % 2, 0));

                for (value_t x = x_interval.start; x < x_interval.end; ++x)
                {
                    const size_type itag         = static_cast<size_type>(x_interval.index) + static_cast<unsigned_value_t>(x);
                    const bool refine            = tag[itag] & static_cast<std::uint8_t>(CellFlag::refine);
                    const bool coarsenAndNotKeep = tag[itag] & static_cast<std::uint8_t>(CellFlag::coarsen)
                                               and not(tag[itag] & static_cast<std::uint8_t>(CellFlag::keep));
                    if (refine and level < mesh.max_level())
                    {
                        ca_remove_p[level].add_point_back(x, yz);
                        if constexpr (dim == 1)
                        {
                            ca_add_p[level + 1].add_interval_back({2 * x, 2 * x + 2}, {});
                        }
                        else
                        {
                            nestedLoop<dim - 1, 0, dim - 2>(0,
                                                            2,
                                                            [&](const auto& inner_stencil)
                                                            {
                                                                add_p_interval.push_back({2 * x, 2 * x + 2});
                                                                if constexpr (dim > 2)
                                                                {
                                                                    add_p_inner_stencil.emplace_back(2 * yz + inner_stencil);
                                                                    add_p_idx.push_back(add_p_interval.size() - 1); // std::iota
                                                                                                                    // on the fly
                                                                }
                                                            });
                        }
                    }
                    else if (coarsenAndNotKeep and level > mesh.min_level())
                    {
                        if (x % 2 == 0 and is_yz_even) // should be modified when using load balancing.
                        {
                            ca_add_m[level - 1].add_point_back(x >> 1, yz >> 1);
                        }
                        ca_remove_m[level].add_point_back(x, yz);
                    }
                } // end for each x
                if (dim != 1 and (it + 1 == end or (it + 1).index()[dim - 2] != yz[dim - 2]))
                {
                    add_list_of_interval_back(add_p_interval, coord_type(2 * yz), add_p_inner_stencil, add_p_idx, ca_add_p[level + 1]);
                    add_p_interval.clear();
                    add_p_inner_stencil.clear();
                    add_p_idx.clear();
                }
            } // end for each interval
        } // end for each level
        return changes;
    }

    template <std::size_t dim, class TInterval, size_t max_size, class Tag>
    CellArray<dim, TInterval, max_size> update_cell_array_from_tag(const CellArray<dim, TInterval, max_size>& old_ca, const Tag& tag)
    {
        ScopedTimer timer("update_cell_array_from_tag");
        const auto& mesh                                          = tag.mesh();
        const auto [ca_add_m, ca_remove_m, ca_add_p, ca_remove_p] = cells_changed_by_tag(old_ca, tag);

        CellArray<dim, TInterval, max_size> new_ca;
        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
        {
            auto set = difference(union_(old_ca[level], ca_add_m[level], ca_add_p[level]), union_(ca_remove_m[level], ca_remove_p[level]));
            set(
                [&](const auto& x_interval, const auto& yz)
                {
                    new_ca[level].add_interval_back(x_interval, yz);
                });
        }
        return new_ca;
    }
}
