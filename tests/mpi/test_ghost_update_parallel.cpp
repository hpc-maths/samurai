// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Parallel ghost-update robustness suite.
//
// Goal: guarantee that update_ghost_mr() produces the correct ghost values in
// parallel for ANY combination of
//   - dimension (2D and 3D),
//   - stencil size (1 -> 5, i.e. ghost width 1 -> 3),
//   - periodic / non-periodic boundaries, and
//   - "tangled" domain decompositions in which the ghost layer of a subdomain
//     reaches THROUGH the neighbouring subdomain and into a third (or fourth)
//     one (thin strips, checkerboards, diagonal bands, Hilbert curves, and a
//     per-cell RandomHash partition that shreds the domain into islands), and
//   - non-cubic, origin-shifted domains (anisotropic cell counts, non-zero and
//     negative cell indices).
//
// The catalog of meshes and decompositions swept below lives in the gtest-free
// header ghost_cases.hpp, shared with the demos/mpi/ghost_cases visualisation
// tool so that the cases validated here and the cases one can inspect in
// ParaView are, by construction, the same. This file adds the two oracles and
// the GoogleTest wiring on top of that catalog.
//
// Two complementary oracles are used.
//
//  (A) Analytic affine oracle (fixture ghost_update_2d).
//      For an affine field u = a + b.x + c.y + d.z sampled at cell centers the
//      MRA projection (average of children) and prediction (Lagrange
//      interpolation) are BOTH exact, so after update_ghost_mr() every ghost
//      strictly inside the domain must hold the exact affine value of its
//      center, whatever the decomposition is. Any wrong/missing/duplicated
//      exchange shows up as a non-affine interior ghost. This is the strongest
//      per-value check, but it can only inspect INTERIOR ghosts (outer ghosts
//      are set by the boundary condition), and the interior margin scales with
//      the ghost width - which is only affordable in 2D (fine coarsest level).
//
//  (B) Decomposition-independence oracle (fixtures ghost_independence_2d/3d).
//      A ghost value is a function of the field and the boundary condition
//      only, never of the partition. So running update_ghost_mr() on a tangled
//      decomposition must reproduce, cell for cell, the values obtained on the
//      reference (no-load-balancing) decomposition, for ANY field. This scales
//      to 3D and to periodicity (the affine field is not periodic, but its
//      wrapped ghosts are still decomposition independent, so periodic meshes
//      are checked on EVERY ghost).
//
//      For non-periodic meshes a thin boundary band (a few fine cells) is
//      excluded: there the Dirichlet-BC ghosts, and the prediction that reads
//      them, are a decomposition-dependent residue that samurai does not
//      currently guarantee (documented as the "out-of-domain ghosts" note in
//      test_lb_ghosts). NB: this residue reaches one prediction stencil INTO the
//      domain in 3D, whereas in 2D the boundary-adjacent ghosts are already
//      decomposition independent - an asymmetry worth keeping in mind. The
//      genuine cross-rank exchange (interior ghosts and level-jump
//      projection/prediction ghosts, i.e. the ghosts that span several
//      subdomains) is fully checked.
//
//  (C) Adaptation oracle (fixtures adaptation_independence_2d/3d).
//      The ghosts are filled with garbage, then the mesh is adapted on the
//      reference and on a tangled decomposition: both must give the same cells
//      and values. It checks the ghosts outside the domain that the detail
//      computation reads, which (B) leaves out.
//
// Every combination is a distinct GoogleTest case so a failure pinpoints it,
// and each executable is run at np = 2, 3, 4 by CTest.
//
// This suite surfaced a real bug: the 3D periodic ghost update deadlocked/crashed
// intermittently under MPI because update_ghost_periodic reused its MPI request
// vector across periodic dimensions (double wait_all on completed boost::mpi
// serialized requests). Fixed in update_periodic.hpp; the 3D periodic cases below
// are the regression guard.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>

#include "ghost_cases.hpp"
#include "mpi_test_utils.hpp"

namespace mpi = boost::mpi;

namespace
{
    using namespace samurai::ghost_cases;

    // Global max number of MPI neighbours: > 1 means at least one subdomain's
    // ghosts span more than one foreign subdomain.
    template <class Field>
    std::size_t max_mpi_neighbours(Field& u)
    {
        mpi::communicator world;
        return mpi::all_reduce(world, u.mesh().mpi_neighbourhood().size(), mpi::maximum<std::size_t>());
    }

    // ---- (A) analytic affine oracle --------------------------------------

    template <std::size_t Dim, class Field>
    void expect_affine_interior_ghosts(Field& u, int stencil_size, const std::string& ctx)
    {
        using mesh_id_t = typename config<Dim>::mesh_id_t;
        samurai::update_ghost_mr(u);

        auto& mesh      = u.mesh();
        const double dx = mesh.cell_length(mesh.min_level());
        // Stay away from the physical boundary: outer ghosts there are set by the
        // boundary condition (and by coarse projection ghosts reaching down below
        // min_level), not by the inter-rank exchange. The excluded band grows with
        // the ghost width so the test is fair at every stencil size.
        const double margin = (2. * ghost_width_of(stencil_size) + 2.) * dx;

        // Real cells were written by hand and trivially hold the affine value;
        // only the GHOSTS are produced by update_ghost_mr, so the oracle must be
        // applied to them alone.
        std::set<std::array<long, Dim + 1>> real_cells;
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](const auto& cell)
                               {
                                   std::array<long, Dim + 1> key{};
                                   key[0] = static_cast<long>(cell.level);
                                   for (std::size_t d = 0; d < Dim; ++d)
                                   {
                                       key[d + 1] = static_cast<long>(cell.indices[d]);
                                   }
                                   real_cells.insert(key);
                               });

        mpi::communicator world;
        bool ok                    = true;
        double maxerr              = 0.;
        int shown                  = 0;
        std::size_t checked_ghosts = 0;
        samurai::for_each_cell(mesh[mesh_id_t::reference],
                               [&](const auto& cell)
                               {
                                   std::array<long, Dim + 1> key{};
                                   key[0] = static_cast<long>(cell.level);
                                   for (std::size_t d = 0; d < Dim; ++d)
                                   {
                                       key[d + 1] = static_cast<long>(cell.indices[d]);
                                   }
                                   if (real_cells.count(key))
                                   {
                                       return; // real cell: not produced by the exchange
                                   }

                                   bool interior = true;
                                   for (std::size_t d = 0; d < Dim; ++d)
                                   {
                                       const double xc = cell.center(d);
                                       if (xc < margin || xc > 1. - margin)
                                       {
                                           interior = false;
                                           break;
                                       }
                                   }
                                   if (!interior)
                                   {
                                       return;
                                   }
                                   ++checked_ghosts;
                                   const double err = std::abs(u[cell] - affine_at_center<Dim>(cell));
                                   maxerr           = std::max(maxerr, err);
                                   if (err >= 1e-11 && shown < 8)
                                   {
                                       std::cerr << "[rank " << world.rank() << "] " << ctx << ": bad ghost level " << cell.level
                                                 << " value " << u[cell] << " expected " << affine_at_center<Dim>(cell) << std::endl;
                                       ++shown;
                                   }
                                   ok = ok && err < 1e-11;
                               });
        if (!ok)
        {
            std::cerr << "[rank " << world.rank() << "] " << ctx << ": max interior ghost error " << maxerr << std::endl;
        }
        EXPECT_TRUE_ALL_RANKS(ok);

        // Guard against a vacuous pass: the interior region must actually contain
        // ghosts that were checked, otherwise the oracle proves nothing.
        const std::size_t total_checked = mpi::all_reduce(world, checked_ghosts, std::plus<std::size_t>());
        EXPECT_GT(total_checked, 0u) << ctx << ": no interior ghost was checked (margin too large?)";
    }

    // ---- (B) decomposition-independence oracle ---------------------------

    // Gather, on rank 0, the reference set (real cells + ghosts) of every rank as
    // a map (level, indices...) -> value. `consistent` is set to false if two
    // ranks report the same cell with different values (a ghost that disagrees
    // across ranks - already a bug on its own).
    //
    // `boundary_margin` > 0 (non-periodic case) drops every cell whose center is
    // within that physical distance of the domain boundary. This removes the
    // outer/boundary ghosts (set by the boundary condition) AND the thin in-domain
    // band next to them: the prediction stencil of a near-boundary ghost reaches
    // the coarse boundary ghosts, which are a decomposition-dependent residue that
    // samurai does not currently guarantee (see the "out-of-domain ghosts" note in
    // test_lb_ghosts). A periodic mesh passes margin = 0: every ghost wraps back
    // into the domain and must be decomposition independent, so all are checked.
    template <std::size_t Dim, class Field>
    std::map<std::array<long, Dim + 1>, double>
    gather_reference(Field& u, bool& consistent, double boundary_margin, const DomainCorner<Dim>& lo, const DomainCorner<Dim>& hi)
    {
        using mesh_id_t         = typename config<Dim>::mesh_id_t;
        constexpr std::size_t W = Dim + 2; // level + indices + value

        mpi::communicator world;
        std::vector<double> local;
        samurai::for_each_cell(u.mesh()[mesh_id_t::reference],
                               [&](const auto& cell)
                               {
                                   if (boundary_margin > 0.)
                                   {
                                       bool near_boundary = false;
                                       for (std::size_t d = 0; d < Dim; ++d)
                                       {
                                           const double xc = cell.center(d);
                                           if (xc < lo[d] + boundary_margin || xc > hi[d] - boundary_margin)
                                           {
                                               near_boundary = true;
                                               break;
                                           }
                                       }
                                       if (near_boundary)
                                       {
                                           return;
                                       }
                                   }
                                   local.push_back(static_cast<double>(cell.level));
                                   for (std::size_t d = 0; d < Dim; ++d)
                                   {
                                       local.push_back(static_cast<double>(cell.indices[d]));
                                   }
                                   local.push_back(u[cell]);
                               });

        std::vector<std::vector<double>> all;
        mpi::gather(world, local, all, 0);

        std::map<std::array<long, Dim + 1>, double> state;
        consistent = true;
        if (world.rank() == 0)
        {
            for (const auto& chunk : all)
            {
                for (std::size_t k = 0; k + W <= chunk.size(); k += W)
                {
                    std::array<long, Dim + 1> key{};
                    for (std::size_t d = 0; d <= Dim; ++d)
                    {
                        key[d] = static_cast<long>(std::llround(chunk[k + d]));
                    }
                    const double value = chunk[k + Dim + 1];
                    auto it            = state.find(key);
                    if (it == state.end())
                    {
                        state.emplace(key, value);
                    }
                    else if (std::abs(it->second - value) > 1e-11)
                    {
                        consistent = false;
                    }
                }
            }
        }
        return state;
    }

    // The ghost values on a tangled decomposition must match, cell for cell, the
    // values on the reference (no-LB) decomposition - boundary ghosts included.
    //
    // NB: the mesh must outlive the field it is bound to (the field holds only a
    // reference to it), so both meshes are kept in local variables here.
    template <std::size_t Dim>
    void
    expect_decomposition_independent(Geometry geom, DomainShape shape, int stencil_size, bool periodic, Decomp decomp, const std::string& ctx)
    {
        mpi::communicator world;

        DomainCorner<Dim> lo, hi;
        domain_bounds<Dim>(shape, lo, hi);

        auto mesh_ref = build_mesh_on_domain<Dim>(geom, shape, stencil_size, periodic, lo, hi);
        auto u_ref    = samurai::make_scalar_field<double>("u", mesh_ref);
        fill_affine<Dim>(u_ref, periodic);
        // Non-periodic: exclude a boundary band, where the Dirichlet-BC ghosts
        // (and the prediction that reads them) are a decomposition-dependent
        // residue outside samurai's guarantees. Scaled to the coarsest cells so
        // the band is thick enough whatever the finest level of the geometry.
        const double margin = periodic ? 0. : (ghost_width_of(stencil_size) + 2.) * mesh_ref.cell_length(mesh_ref.min_level());
        apply_decomposition<Dim>(Decomp::None, u_ref);
        samurai::update_ghost_mr(u_ref);
        bool ref_consistent = true;
        auto ref            = gather_reference<Dim>(u_ref, ref_consistent, margin, lo, hi);

        auto mesh_tst = build_mesh_on_domain<Dim>(geom, shape, stencil_size, periodic, lo, hi);
        auto u_tst    = samurai::make_scalar_field<double>("u", mesh_tst);
        fill_affine<Dim>(u_tst, periodic);
        apply_decomposition<Dim>(decomp, u_tst);
        if (world.size() >= 3 && is_tangled(decomp))
        {
            EXPECT_GE(max_mpi_neighbours(u_tst), 2u) << ctx << ": decomposition is not tangled";
        }
        samurai::update_ghost_mr(u_tst);
        bool tst_consistent = true;
        auto tst            = gather_reference<Dim>(u_tst, tst_consistent, margin, lo, hi);

        bool ok = true;
        if (world.rank() == 0)
        {
            ok = ref_consistent && tst_consistent;
            if (!ref_consistent)
            {
                std::cerr << ctx << ": reference decomposition holds inconsistent ghosts across ranks" << std::endl;
            }
            if (!tst_consistent)
            {
                std::cerr << ctx << ": tangled decomposition holds inconsistent ghosts across ranks" << std::endl;
            }

            std::size_t shared = 0;
            int shown          = 0;
            double maxerr      = 0.;
            for (const auto& [key, value] : ref)
            {
                auto it = tst.find(key);
                if (it == tst.end())
                {
                    continue; // the two decompositions need not own the same ghost set
                }
                ++shared;
                const double err = std::abs(it->second - value);
                maxerr           = std::max(maxerr, err);
                if (err > 1e-11)
                {
                    ok = false;
                    if (shown++ < 8)
                    {
                        std::cerr << ctx << ": ghost mismatch at level " << key[0] << ": reference " << value << " vs tangled "
                                  << it->second << std::endl;
                    }
                }
            }
            if (shared == 0)
            {
                ok = false;
                std::cerr << ctx << ": no shared ghost between the two decompositions" << std::endl;
            }
            if (!ok)
            {
                std::cerr << ctx << ": max ghost mismatch " << maxerr << " over " << shared << " shared cells" << std::endl;
            }
        }
        mpi::broadcast(world, ok, 0);
        EXPECT_TRUE_ALL_RANKS(ok);
    }

    // ---- (A) matrix: 2D analytic affine oracle ---------------------------

    std::string case_name(const testing::TestParamInfo<Case>& info)
    {
        return case_label(info.param);
    }

    class ghost_update_2d : public samurai_test::MpiTest,
                            public testing::WithParamInterface<Case>
    {
    };

    TEST_P(ghost_update_2d, affine_interior_ghosts)
    {
        const Case c          = GetParam();
        const std::string ctx = case_label(c);
        mpi::communicator world;

        auto mesh = build_mesh<2>(c.geom, c.stencil_size, /*periodic=*/false);
        auto u    = samurai::make_scalar_field<double>("u", mesh);
        u.fill(0.);
        samurai::for_each_cell(mesh[config<2>::mesh_id_t::cells],
                               [&](const auto& cell)
                               {
                                   u[cell] = affine_at_center<2>(cell);
                               });
        samurai::make_bc<samurai::Dirichlet<1>>(u,
                                                [](const auto&, const auto&, const auto& coords)
                                                {
                                                    return affine_at_coords<2>(coords);
                                                });

        apply_decomposition<2>(c.decomp, u);

        // Property 1: the decomposition is actually tangled - a subdomain has at
        // least two MPI neighbours, i.e. its ghosts span several subdomains.
        if (world.size() >= 3 && is_tangled(c.decomp))
        {
            EXPECT_GE(max_mpi_neighbours(u), 2u) << ctx << ": decomposition is not tangled";
        }

        // Property 2: every interior ghost is exactly affine.
        expect_affine_interior_ghosts<2>(u, c.stencil_size, ctx);
    }

    INSTANTIATE_TEST_SUITE_P(all, ghost_update_2d, testing::ValuesIn(make_cases()), case_name);

    // Every value that is not a cell is overwritten with `value`, standing for
    // whatever the memory held before.
    template <std::size_t Dim, class Field>
    void poison_ghosts(Field& u, double value)
    {
        using mesh_id_t = typename config<Dim>::mesh_id_t;
        auto& mesh      = u.mesh();
        for (std::size_t level = mesh[mesh_id_t::reference].min_level(); level <= mesh[mesh_id_t::reference].max_level(); ++level)
        {
            auto ghosts = samurai::difference(mesh[mesh_id_t::reference][level], mesh[mesh_id_t::cells][level]);
            ghosts(
                [&](const auto& i, const auto& index)
                {
                    auto v = u(level, i, index);
                    std::fill(v.begin(), v.end(), value);
                });
        }
    }

    // (level, indices, value) of every cell, gathered on rank 0.
    template <std::size_t Dim, class Field>
    std::map<std::array<long, Dim + 1>, double> gather_cells(const Field& u)
    {
        using mesh_id_t = typename config<Dim>::mesh_id_t;
        mpi::communicator world;
        std::vector<double> local;
        samurai::for_each_cell(u.mesh()[mesh_id_t::cells],
                               [&](const auto& cell)
                               {
                                   local.push_back(static_cast<double>(cell.level));
                                   for (std::size_t d = 0; d < Dim; ++d)
                                   {
                                       local.push_back(static_cast<double>(cell.indices[d]));
                                   }
                                   local.push_back(u[cell]);
                               });
        std::vector<std::vector<double>> all;
        mpi::gather(world, local, all, 0);
        std::map<std::array<long, Dim + 1>, double> cells;
        for (const auto& chunk : all)
        {
            for (std::size_t k = 0; k + Dim + 2 <= chunk.size(); k += Dim + 2)
            {
                std::array<long, Dim + 1> key{};
                for (std::size_t d = 0; d <= Dim; ++d)
                {
                    key[d] = std::lround(chunk[k + d]);
                }
                cells.emplace(key, chunk[k + Dim + 1]);
            }
        }
        return cells;
    }

    // The cells gathered with the reference decomposition and with a tangled
    // one are the same, with the same values.
    template <std::size_t Dim>
    void expect_same_cells(const std::map<std::array<long, Dim + 1>, double>& ref,
                           const std::map<std::array<long, Dim + 1>, double>& tst,
                           const std::string& ctx)
    {
        mpi::communicator world;

        bool ok = true;
        if (world.rank() == 0)
        {
            ok = ref.size() == tst.size();
            if (!ok)
            {
                std::cerr << ctx << ": " << ref.size() << " cells with the reference decomposition, " << tst.size()
                          << " with the tangled one" << std::endl;
            }
            int shown = 0;
            for (const auto& [key, value] : ref)
            {
                auto it = tst.find(key);
                if (it == tst.end() || it->second != value)
                {
                    ok = false;
                    if (shown++ < 4)
                    {
                        std::cerr << ctx << ": cell at level " << key[0] << " differs or is missing" << std::endl;
                    }
                }
            }
        }
        mpi::broadcast(world, ok, 0);
        EXPECT_TRUE_ALL_RANKS(ok);
    }

    // The mesh adaptation must give the same cells whatever the decomposition
    // and whatever the ghosts held before the update. The detail computation
    // reads the edge and corner ghosts outside the domain (outside in several
    // directions); next to a subdomain interface they used to be neither
    // computed nor received, so leftover memory decided the refinement.
    template <std::size_t Dim>
    void expect_adaptation_decomposition_independent(Geometry geom, int stencil_size, Decomp decomp, const std::string& ctx)
    {
        mpi::communicator world;

        auto run = [&](Decomp d)
        {
            auto mesh = build_mesh<Dim>(geom, stencil_size, /*periodic=*/false);
            auto u    = samurai::make_scalar_field<double>("u", mesh);
            fill_affine<Dim>(u, /*periodic=*/false);
            apply_decomposition<Dim>(d, u);
            poison_ghosts<Dim>(u, 1e30);
            samurai::make_MRAdapt(u)(samurai::mra_config().epsilon(1e-3));
            return gather_cells<Dim>(u);
        };

        expect_same_cells<Dim>(run(Decomp::None), run(decomp), ctx);
    }

    struct ACase
    {
        int stencil_size;
        Geometry geom;
        Decomp decomp;
    };

    inline std::vector<ACase> make_acases()
    {
        std::vector<ACase> cases;
        for (Geometry g : {Geometry::CornerQuadrant, Geometry::AdaptedComplex})
        {
            for (int s : {2, 5})
            {
                // FineCheckerboard and RandomHash split the children of a cell
                // between ranks, so the reference of no rank holds all the
                // children of some coarse ghosts outside the domain.
                for (Decomp d : {Decomp::Hilbert, Decomp::FineCheckerboard, Decomp::RandomHash})
                {
                    cases.push_back({s, g, d});
                }
            }
        }
        return cases;
    }

    std::string acase_label(const ACase& c)
    {
        return std::string("s") + std::to_string(c.stencil_size) + "_" + geom_name(c.geom) + "_" + decomp_name(c.decomp);
    }

    std::string acase_name(const testing::TestParamInfo<ACase>& info)
    {
        return acase_label(info.param);
    }

    class adaptation_independence_2d : public samurai_test::MpiTest,
                                       public testing::WithParamInterface<ACase>
    {
    };

    TEST_P(adaptation_independence_2d, same_cells_as_reference)
    {
        const ACase c = GetParam();
        expect_adaptation_decomposition_independent<2>(c.geom, c.stencil_size, c.decomp, "2d_" + acase_label(c));
    }

    INSTANTIATE_TEST_SUITE_P(all, adaptation_independence_2d, testing::ValuesIn(make_acases()), acase_name);

    // The tags a periodic ghost and its image share (update_tag_periodic) do
    // not depend on the decomposition: every cell ends with the union of its
    // tag and of those of its periodic ghosts, held by this rank or by another.
    template <std::size_t Dim>
    void expect_periodic_tags_decomposition_independent(Geometry geom, int stencil_size, Decomp decomp, const std::string& ctx)
    {
        using mesh_id_t = typename config<Dim>::mesh_id_t;

        auto run = [&](Decomp d)
        {
            auto mesh = build_mesh<Dim>(geom, stencil_size, /*periodic=*/true);
            auto u    = samurai::make_scalar_field<double>("u", mesh);
            fill_affine<Dim>(u, /*periodic=*/true);
            apply_decomposition<Dim>(d, u);

            // a tag per cell and per ghost, read from its level and its coordinates:
            // the same on every rank that holds it, and not the one of its periodic image
            auto tag = samurai::make_scalar_field<std::uint8_t>("tag", u.mesh());
            tag.fill(0);
            samurai::for_each_cell(u.mesh()[mesh_id_t::reference],
                                   [&](const auto& cell)
                                   {
                                       std::size_t h = cell.level * 7919;
                                       for (std::size_t k = 0; k < Dim; ++k)
                                       {
                                           h = h * 1099511628211ULL + static_cast<std::size_t>(cell.indices[k] + 100000);
                                       }
                                       tag[cell] = static_cast<std::uint8_t>((h % 1000003) % 7);
                                   });
            const auto& ref = u.mesh()[mesh_id_t::reference];
            for (std::size_t level = ref.min_level(); level <= ref.max_level(); ++level)
            {
                samurai::update_tag_periodic(level, tag);
            }
            return gather_cells<Dim>(tag);
        };

        expect_same_cells<Dim>(run(Decomp::None), run(decomp), ctx);
    }

    class periodic_tags_independence_2d : public samurai_test::MpiTest,
                                          public testing::WithParamInterface<ACase>
    {
    };

    TEST_P(periodic_tags_independence_2d, same_tags_as_reference)
    {
        const ACase c = GetParam();
        expect_periodic_tags_decomposition_independent<2>(c.geom, c.stencil_size, c.decomp, "2d_periodic_tags_" + acase_label(c));
    }

    INSTANTIATE_TEST_SUITE_P(all, periodic_tags_independence_2d, testing::ValuesIn(make_acases()), acase_name);

    class adaptation_independence_3d : public samurai_test::MpiTest,
                                       public testing::WithParamInterface<ACase>
    {
    };

    TEST_P(adaptation_independence_3d, same_cells_as_reference)
    {
        const ACase c = GetParam();
        expect_adaptation_decomposition_independent<3>(c.geom, c.stencil_size, c.decomp, "3d_" + acase_label(c));
    }

    INSTANTIATE_TEST_SUITE_P(all, adaptation_independence_3d, testing::ValuesIn(make_acases()), acase_name);

    // The same on a domain that is not a whole number of cells long at the coarse levels, whatever the
    // directions that are periodic: the adaptation keeps the cells near the cut faces at a level where it
    // is one, on every rank, so that no cell overruns the domain and the ghosts hold the right values.
    class adaptation_on_a_cut_domain : public samurai_test::MpiTest,
                                       public testing::WithParamInterface<Decomp>
    {
    };

    TEST_P(adaptation_on_a_cut_domain, same_cells_as_reference)
    {
        constexpr std::size_t min_level = 2;
        constexpr std::size_t max_level = 6;
        constexpr double length         = 3.0625; // whole cells from level 4 on
        using mesh_id_t                 = config<2>::mesh_id_t;

        // the averages of a sine wave on the cells
        const auto average = [](const auto& cell)
        {
            const double k = 2. * M_PI / length;
            const double x = cell.corner(0);
            return (std::cos(k * x) - std::cos(k * (x + cell.length))) / (k * cell.length);
        };

        const auto run = [&](Decomp decomp, const std::array<bool, 2>& periodic)
        {
            const samurai::Box<double, 2> box({0., 0.}, {length, 1.});
            auto mesh_config = samurai::mesh_config<2>()
                                   .min_level(min_level)
                                   .max_level(max_level)
                                   .periodic(periodic)
                                   .scaling_factor(1.)
                                   .disable_args_parse();
            auto mesh = samurai::mra::make_mesh(box, mesh_config);
            auto u    = samurai::make_scalar_field<double>("u", mesh);
            if (!periodic[0] || !periodic[1])
            {
                samurai::make_bc<samurai::Neumann<1>>(u, 0.);
            }
            for (std::size_t k = 0; k < 2; ++k)
            {
                apply_decomposition<2>(decomp, u);
                u.resize();
                samurai::for_each_cell(u.mesh(),
                                       [&](const auto& cell)
                                       {
                                           const double x = cell.center(0) - 0.5 * length;
                                           u[cell]        = std::exp(-300. * x * x);
                                       });
                samurai::make_MRAdapt(u)(samurai::mra_config().epsilon(1e-3));
            }

            u.fill(std::nan(""));
            double area = 0.;
            samurai::for_each_cell(u.mesh(),
                                   [&](const auto& cell)
                                   {
                                       area += cell.length * cell.length;
                                       u[cell] = average(cell);
                                   });
            EXPECT_DOUBLE_EQ(mpi::all_reduce(mpi::communicator(), area, std::plus<double>()), length);

            samurai::update_ghost_mr(u);
            const std::size_t coarsest = mpi::all_reduce(mpi::communicator(),
                                                         u.mesh()[mesh_id_t::cells].min_level(),
                                                         mpi::minimum<std::size_t>());
            // Third order when everything is periodic. Next to a boundary condition, the ghosts are less
            // accurate: only check that those inside the domain are filled.
            const bool all_periodic = periodic[0] && periodic[1];
            bool accurate           = true;
            for (std::size_t level = coarsest; level <= max_level; ++level)
            {
                samurai::for_each_cell(
                    u.mesh()[mesh_id_t::cells_and_ghosts][level],
                    [&](const auto& cell)
                    {
                        // false for NaN too
                        const double error = std::abs(u[cell] - average(cell));
                        const bool inside  = cell.center(0) > 0. && cell.center(0) < length && cell.center(1) > 0. && cell.center(1) < 1.;
                        if (all_periodic || inside)
                        {
                            accurate = accurate && error < (all_periodic ? 20. * std::pow(2. * cell.length / length, 3) : 1.);
                        }
                    });
            }
            EXPECT_TRUE_ALL_RANKS(accurate);
            return gather_cells<2>(u);
        };

        using periodicity_t = std::array<bool, 2>;
        for (const auto& periodic : {
                 periodicity_t{true,  true },
                 periodicity_t{true,  false},
                 periodicity_t{false, false}
        })
        {
            const std::string name = "cut domain, periodic " + std::to_string(periodic[0]) + std::to_string(periodic[1]) + ", ";
            expect_same_cells<2>(run(Decomp::None, periodic), run(GetParam(), periodic), name + decomp_name(GetParam()));
        }
    }

    // On the same domain with a Dirichlet condition along x and y periodic or not, a field affine along x:
    // whatever the decomposition, the ghosts inside the domain, those next to a cell, and those behind the
    // cells that overrun the domain hold the exact values.
    TEST_P(adaptation_on_a_cut_domain, affine_field)
    {
        constexpr std::size_t min_level = 2;
        constexpr std::size_t max_level = 5;
        constexpr double length         = 3.0625; // whole cells from level 4 on
        using mesh_id_t                 = config<2>::mesh_id_t;

        const auto affine = [](const auto& x)
        {
            return 1. + 2. * x[0];
        };

        for (const bool periodic_y : {false, true})
        {
            SCOPED_TRACE("periodic along y " + std::to_string(periodic_y));
            const samurai::Box<double, 2> box({0., 0.}, {length, 1.});
            auto mesh_config = samurai::mesh_config<2>()
                                   .min_level(min_level)
                                   .max_level(max_level)
                                   .periodic(std::array<bool, 2>{false, periodic_y})
                                   .scaling_factor(1.)
                                   .disable_args_parse();
            auto mesh = samurai::mra::make_mesh(box, mesh_config);
            auto u    = samurai::make_scalar_field<double>("u", mesh);
            samurai::make_bc<samurai::Dirichlet<1>>(u,
                                                    [&](const auto&, const auto&, const auto& x)
                                                    {
                                                        return affine(x);
                                                    });
            for (std::size_t k = 0; k < 2; ++k)
            {
                apply_decomposition<2>(GetParam(), u);
                u.resize();
                samurai::for_each_cell(u.mesh(),
                                       [&](const auto& cell)
                                       {
                                           const double x = cell.center(0) - 0.5 * length;
                                           u[cell]        = affine(cell.center()) + std::exp(-300. * x * x);
                                       });
                samurai::make_MRAdapt(u)(samurai::mra_config().epsilon(1e-3));
            }
            u.resize();
            u.fill(std::nan(""));
            samurai::for_each_cell(u.mesh(),
                                   [&](const auto& cell)
                                   {
                                       u[cell] = affine(cell.center());
                                   });
            samurai::update_ghost_mr(u);

            const auto& adapted        = u.mesh();
            const std::size_t coarsest = mpi::all_reduce(mpi::communicator(),
                                                         adapted[mesh_id_t::cells].min_level(),
                                                         mpi::minimum<std::size_t>());
            bool exact                 = true;
            int nb_behind              = 0;
            for (std::size_t level = coarsest; level <= max_level; ++level)
            {
                const auto check = [&](const auto& cell)
                {
                    exact = exact && std::abs(u[cell] - affine(cell.center())) < 1e-11; // false for NaN too
                };
                auto inside = samurai::intersection(adapted[mesh_id_t::cells_and_ghosts][level], adapted.domain(level));
                samurai::for_each_cell(adapted, inside, check);
                for (const int side : {-1, 1})
                {
                    const samurai::DirectionVector<2> direction{side, 0};
                    auto next_to_a_cell = samurai::difference(
                        samurai::intersection(adapted[mesh_id_t::cells_and_ghosts][level],
                                              samurai::translate(adapted[mesh_id_t::cells][level], direction)),
                        adapted.domain(level));
                    samurai::for_each_cell(adapted, next_to_a_cell, check);
                }
                // the first ghost that lies entirely beyond the end of the domain, next to a projected cell of this rank
                const samurai::DirectionVector<2> to_the_right{1, 0};
                auto behind = samurai::difference(samurai::intersection(adapted[mesh_id_t::reference][level],
                                                                        samurai::translate(adapted.get_union()[level], to_the_right)),
                                                  adapted.domain(level));
                samurai::for_each_cell(adapted,
                                       behind,
                                       [&](const auto& cell)
                                       {
                                           if (level < 4 && cell.center(1) > 0. && cell.center(1) < 1.)
                                           {
                                               ++nb_behind;
                                               check(cell);
                                           }
                                       });
            }
            EXPECT_TRUE_ALL_RANKS(exact);
            EXPECT_GT(mpi::all_reduce(mpi::communicator(), nb_behind, std::plus<int>()), 0);
        }
    }

    INSTANTIATE_TEST_SUITE_P(all,
                             adaptation_on_a_cut_domain,
                             testing::Values(Decomp::Hilbert, Decomp::FineCheckerboard, Decomp::RandomHash),
                             [](const testing::TestParamInfo<Decomp>& param_info)
                             {
                                 return std::string(decomp_name(param_info.param));
                             });

    // ---- (B) matrix: decomposition independence (2D + 3D, periodic) -------

    std::string icase_name(const testing::TestParamInfo<ICase>& info)
    {
        return icase_label(info.param);
    }

    class ghost_independence_2d : public samurai_test::MpiTest,
                                  public testing::WithParamInterface<ICase>
    {
    };

    TEST_P(ghost_independence_2d, ghosts_match_reference)
    {
        const ICase c = GetParam();
        expect_decomposition_independent<2>(c.geom, c.domain, c.stencil_size, c.periodic, c.decomp, "2d_" + icase_label(c));
    }

    INSTANTIATE_TEST_SUITE_P(all, ghost_independence_2d, testing::ValuesIn(make_icases()), icase_name);

    class ghost_independence_3d : public samurai_test::MpiTest,
                                  public testing::WithParamInterface<ICase>
    {
    };

    TEST_P(ghost_independence_3d, ghosts_match_reference)
    {
        const ICase c = GetParam();
        // Regression: the 3D periodic ghost update used to deadlock/crash
        // intermittently under MPI because update_ghost_periodic reused its MPI
        // request vector across periodic dimensions, calling wait_all() again on
        // already-completed boost::mpi serialized requests. Fixed by scoping the
        // request vector per dimension in update_periodic.hpp.
        expect_decomposition_independent<3>(c.geom, c.domain, c.stencil_size, c.periodic, c.decomp, "3d_" + icase_label(c));
    }

    INSTANTIATE_TEST_SUITE_P(all, ghost_independence_3d, testing::ValuesIn(make_icases()), icase_name);
}
