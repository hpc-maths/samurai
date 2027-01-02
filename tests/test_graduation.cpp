// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <stdexcept>

#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/box.hpp>
#include <samurai/cell_array.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/mesh.hpp>

namespace samurai
{
    TEST(graduation, dim_1)
    {
        constexpr size_t dim = 1;
        CellList<dim> cl;
        cl[0][{}].add_interval({1, 2});
        cl[5][{}].add_interval({0, 1});
        CellArray<dim> ca{cl};

        samurai::make_graduation(ca);
        EXPECT_TRUE(is_graduated(ca));
    }

    TEST(graduation, keeps_the_origin_and_the_scaling_factor)
    {
        constexpr size_t dim = 1;
        CellList<dim> cl({-3.}, 2.5);
        cl[0][{}].add_interval({1, 2});
        cl[5][{}].add_interval({0, 1});
        CellArray<dim> ca{cl};

        samurai::make_graduation(ca);
        for (std::size_t level = 0; level <= 5; ++level)
        {
            EXPECT_EQ(ca[level].origin_point()[0], -3.);
            EXPECT_EQ(ca[level].scaling_factor(), 2.5);
        }
    }

    TEST(graduation, dim_2)
    {
        constexpr size_t dim = 2;
        CellList<dim> cl;
        cl[0][{}].add_interval({1, 2});
        cl[5][{}].add_interval({0, 1});
        CellArray<dim> ca{cl};

        samurai::make_graduation(ca);
        EXPECT_TRUE(is_graduated(ca));
    }

    TEST(graduation, dim_3)
    {
        constexpr size_t dim = 3;
        CellList<dim> cl;
        cl[0][{1, 1}].add_interval({1, 2});
        cl[5][{0, 0}].add_interval({0, 1});
        CellArray<dim> ca{cl};

        samurai::make_graduation(ca);
        EXPECT_TRUE(is_graduated(ca));
    }

    // Build the 1D domain pyramid [0, n) at `top_level`, projected down to level 0, as the
    // multi-level CellArray make_graduation expects (domain[l] = domain at level l).
    static CellArray<1> domain_pyramid_1d(int top_level, int n_cells_top)
    {
        CellList<1> cl;
        for (int l = top_level; l >= 0; --l)
        {
            const int n = n_cells_top >> (top_level - l);
            cl[static_cast<std::size_t>(l)][{}].add_interval({0, n});
        }
        return CellArray<1>{cl};
    }

    // Boundary contiguity exercised end to end through the production make_graduation (the
    // folded single pass). A level-4 run [14,16) touches the right physical boundary and a
    // level-3 cell [6,7) (fine [12,14)) sits one coarse cell inside it. For a wide stencil
    // that L3 cell must be refined to level 4 so the boundary run is thick enough. The mesh
    // tiles the domain (coverage == domain).
    static void expect_boundary_refined(int radius)
    {
        const std::array<bool, 1> is_periodic{false};

        struct DummyMesh
        {
        };

        std::vector<MPI_Subdomain<DummyMesh>> no_neighbours;

        CellList<1> cl;
        cl[4][{}].add_interval({14, 16});
        cl[3][{}].add_interval({0, 7});
        CellArray<1> ca{cl};

        make_graduation(ca, domain_pyramid_1d(4, 16), no_neighbours, is_periodic, size_t{1}, radius);

        EXPECT_TRUE(is_graduated(ca));

        // The boundary-adjacent level-3 cell [6,7) must have been refined to level 4, so
        // nothing remains at level 3 there.
        CellList<1> hole_cl;
        hole_cl[3][{}].add_interval({6, 7});
        const LevelCellArray<1> hole = CellArray<1>{hole_cl}[3];
        size_t remaining             = 0;
        intersection(ca[3], hole)
            .on(3)(
                [&](const auto&, const auto&)
                {
                    ++remaining;
                });
        EXPECT_EQ(remaining, 0u) << "the boundary-adjacent level-3 cell must be refined (radius=" << radius << ")";
    }

    TEST(graduation, boundary_contiguity_radius2)
    {
        expect_boundary_refined(2);
    }

    TEST(graduation, boundary_contiguity_radius3)
    {
        expect_boundary_refined(3);
    }

    // Corner coupling (2D). At a domain corner two physical boundary faces meet, so the
    // boundary run extended along one face can create cells that then need extension along
    // the perpendicular face. This reproduces the exact mesh (a central level-5 block inside
    // a level-4 frame, radius 3) that exposed a fused single-pass under-refinement at the
    // corners: the fine level must be pulled into the corner, which needs the per-level
    // extension to be iterated until the corner region stabilises.
    TEST(graduation, boundary_contiguity_corner_2d)
    {
        constexpr size_t dim = 2;

        // domain pyramid: [0, 16)^2 at level 4 (= [0, 32)^2 at level 5), down to level 0.
        CellList<dim> domain_cl;
        for (int l = 5; l >= 0; --l)
        {
            const int n = 32 >> (5 - l);
            for (int j = 0; j < n; ++j)
            {
                domain_cl[static_cast<std::size_t>(l)][{j}].add_interval({0, n});
            }
        }
        CellArray<dim> domain{domain_cl};

        // Tiling input: central level-5 block [4,28)^2 (= [2,14)^2 at level 4) surrounded by
        // a level-4 frame filling [0,16)^2.
        CellList<dim> cl;
        for (int j = 0; j < 16; ++j) // level-4 rows
        {
            if (j < 2 || j >= 14)
            {
                cl[4][{j}].add_interval({0, 16});
            }
            else
            {
                cl[4][{j}].add_interval({0, 2});
                cl[4][{j}].add_interval({14, 16});
            }
        }
        for (int j = 4; j < 28; ++j) // level-5 rows of the central block
        {
            cl[5][{j}].add_interval({4, 28});
        }
        CellArray<dim> ca{cl};

        const std::array<bool, dim> is_periodic{false, false};

        struct DummyMesh
        {
        };

        std::vector<MPI_Subdomain<DummyMesh>> no_neighbours;
        make_graduation(ca, domain, no_neighbours, is_periodic, size_t{1}, 3);

        EXPECT_TRUE(is_graduated(ca));

        // The fine level (5) must be pulled into the bottom-left corner: level 4 must NOT
        // remain at the very corner cell (x=[0,2)@L4, row 0). The buggy single pass left L4
        // there instead of refining to L5.
        CellList<dim> corner_cl;
        corner_cl[4][{0}].add_interval({0, 2});
        const LevelCellArray<dim> corner = CellArray<dim>{corner_cl}[4];
        size_t remaining                 = 0;
        intersection(ca[4], corner)
            .on(4)(
                [&](const auto&, const auto&)
                {
                    ++remaining;
                });
        EXPECT_EQ(remaining, 0u) << "the fine level must be pulled into the domain corner (corner coupling)";
    }

    template <std::size_t dim>
    static size_t count_intervals(size_t l, const LevelCellArray<dim>& a)
    {
        size_t n = 0;
        self(a).on(l)(
            [&](const auto&, const auto&)
            {
                ++n;
            });
        return n;
    }

    template <std::size_t dim>
    static bool same_lca(size_t l, const LevelCellArray<dim>& a, const LevelCellArray<dim>& b)
    {
        return count_intervals(l, LevelCellArray<dim>(difference(a, b).on(l))) == 0
            && count_intervals(l, LevelCellArray<dim>(difference(b, a).on(l))) == 0;
    }

    // With every direction periodic, the domain has no face: a stencil of radius 2 asks for no
    // boundary contiguity, and the graduation is the one of radius 1, which wraps the grading
    // of a fine corner around to the three other corners.
    TEST(graduation, fully_periodic_radius2_has_no_boundary_contiguity)
    {
        constexpr size_t dim = 2;

        // domain pyramid: [0, 32)^2 at level 5, down to level 0
        CellList<dim> domain_cl;
        for (int l = 5; l >= 0; --l)
        {
            const int n = 32 >> (5 - l);
            for (int j = 0; j < n; ++j)
            {
                domain_cl[static_cast<std::size_t>(l)][{j}].add_interval({0, n});
            }
        }
        const CellArray<dim> domain{domain_cl};

        // level 3 everywhere but in the level-3 cell at the bottom-left corner, refined to level 5
        CellList<dim> cl;
        for (int j = 0; j < 8; ++j)
        {
            cl[3][{j}].add_interval({j == 0 ? 1 : 0, 8});
        }
        for (int j = 0; j < 4; ++j)
        {
            cl[5][{j}].add_interval({0, 4});
        }
        const CellArray<dim> cells{cl};

        const std::array<bool, dim> is_periodic{true, true};

        struct DummyMesh
        {
        };

        const std::vector<MPI_Subdomain<DummyMesh>> no_neighbours;
        CellArray<dim> radius1 = cells;
        CellArray<dim> radius2 = cells;
        make_graduation(radius1, domain, no_neighbours, is_periodic, size_t{1}, 1);
        make_graduation(radius2, domain, no_neighbours, is_periodic, size_t{1}, 2);

        for (std::size_t level = 0; level <= CellArray<dim>::max_size; ++level)
        {
            EXPECT_TRUE(same_lca(level, radius1[level], radius2[level])) << "level " << level;
        }
        const auto holds = [&](std::size_t level, int i, int j)
        {
            CellList<dim> one;
            one[level][{j}].add_interval({i, i + 1});
            return !intersection(radius2[level], CellArray<dim>{one}[level]).empty();
        };
        // the level-3 cells at the three other corners are refined to level 4
        for (const auto& [i, j] : {
                 std::pair{7, 0},
                 std::pair{0, 7},
                 std::pair{7, 7}
        })
        {
            EXPECT_FALSE(holds(3, i, j)) << "level-3 cell (" << i << ", " << j << ")";
            EXPECT_TRUE(holds(4, 2 * i, 2 * j)) << "level-4 cell (" << 2 * i << ", " << 2 * j << ")";
        }
    }

    // The fused single-pass boundary helpers (boundary_case1_cells / boundary_case2_cells)
    // must be INDEPENDENT of the MPI partition: a physical-boundary cell owned by a
    // NEIGHBOUR rank must drive exactly the same refinement as if this rank owned it. This
    // is the single-pass analogue of graduation.contiguous_boundary_partition_independent,
    // tested directly on the pure helpers (no real MPI needed) by feeding the boundary run
    // either as this rank's own cells or as a neighbour source.
    TEST(graduation, fused_boundary_case1_partition_independent)
    {
        CellList<1> domain_cl;
        domain_cl[4][{}].add_interval({0, 16});
        domain_cl[3][{}].add_interval({0, 8});
        CellArray<1> domain{domain_cl};
        const std::array<bool, 1> is_periodic{false};
        const int radius   = 3;
        const int n_contig = std::max(radius, 2 * (radius - 2)); // = 3

        CellList<1> bcl;
        bcl[4][{}].add_interval({14, 16}); // level-4 run on the right physical boundary
        const LevelCellArray<1> boundary = CellArray<1>{bcl}[4];
        const LevelCellArray<1> empty4;

        const LevelCellArray<1> all_local = boundary_case1_cells(size_t{4},
                                                                 n_contig,
                                                                 domain,
                                                                 is_periodic,
                                                                 std::vector<LevelCellArray<1>>{boundary});
        const LevelCellArray<1> split     = boundary_case1_cells(size_t{4},
                                                             n_contig,
                                                             domain,
                                                             is_periodic,
                                                             std::vector<LevelCellArray<1>>{empty4, boundary});

        EXPECT_GT(count_intervals(4, all_local), 0u) << "the boundary run must force an inner refinement";
        EXPECT_TRUE(same_lca(4, all_local, split)) << "case-1 refinement must not depend on which rank owns the boundary cell";
    }

    TEST(graduation, fused_boundary_case2_partition_independent)
    {
        CellList<1> domain_cl;
        domain_cl[4][{}].add_interval({0, 16});
        domain_cl[3][{}].add_interval({0, 8});
        CellArray<1> domain{domain_cl};
        const std::array<bool, 1> is_periodic{false};
        const int radius = 3;

        // A level-4 (fine) cell sitting one coarse cell inside the right boundary, so case 2
        // must pull the fine level out to the boundary. Provided either locally or by a neighbour.
        CellList<1> fcl;
        fcl[4][{}].add_interval({12, 14});
        const LevelCellArray<1> fine = CellArray<1>{fcl}[4];
        const LevelCellArray<1> empty4;

        const LevelCellArray<1> all_local = boundary_case2_cells(size_t{4}, radius, domain, is_periodic, std::vector<LevelCellArray<1>>{fine});
        const LevelCellArray<1> split = boundary_case2_cells(size_t{4},
                                                             radius,
                                                             domain,
                                                             is_periodic,
                                                             std::vector<LevelCellArray<1>>{empty4, fine});

        EXPECT_TRUE(same_lca(4, all_local, split)) << "case-2 refinement must not depend on which rank owns the fine cell";
    }

    // The same with hundreds of neighbours, on a domain that is not a box: one level-5 cell out of three
    // of an L-shape is kept, each in its own source. The first source is empty, and neither the number of
    // sources nor their order matters.
    TEST(graduation, fused_boundary_cells_from_many_sources)
    {
        const auto in_domain = [](int i, int j, int n)
        {
            return i < n / 2 || j < n / 2;
        };
        CellList<2> domain_cl;
        for (const int level : {4, 5})
        {
            const int n = 1 << level;
            for (int j = 0; j < n; ++j)
            {
                domain_cl[static_cast<std::size_t>(level)][{j}].add_interval({0, in_domain(n - 1, j, n) ? n : n / 2});
            }
        }
        const CellArray<2> domain{domain_cl};

        LevelCellList<2> all(5);
        std::vector<LevelCellArray<2>> split{LevelCellArray<2>(5)};
        for (int j = 0; j < 32; ++j)
        {
            for (int i = 0; i < 32; ++i)
            {
                if (in_domain(i, j, 32) && (i + 7 * j) % 3 == 0)
                {
                    LevelCellList<2> one(5);
                    one[{j}].add_point(i);
                    all[{j}].add_point(i);
                    split.emplace_back(one);
                }
            }
        }
        const std::vector<LevelCellArray<2>> whole{LevelCellArray<2>(all)};
        ASSERT_GT(split.size(), 200U);
        const std::vector<LevelCellArray<2>> reversed(split.rbegin(), split.rend());
        const std::vector<LevelCellArray<2>> none;

        for (const auto is_periodic : {
                 std::array<bool, 2>{false, false},
                 std::array<bool, 2>{false, true }
        })
        {
            for (const int radius : {2, 3, 5})
            {
                const int n_contig = std::max(radius, 2 * (radius - 2));
                const auto case1   = boundary_case1_cells(size_t{5}, n_contig, domain, is_periodic, whole);
                EXPECT_FALSE(case1.empty());
                EXPECT_TRUE(same_lca(5, case1, boundary_case1_cells(size_t{5}, n_contig, domain, is_periodic, split)));
                EXPECT_TRUE(same_lca(5, case1, boundary_case1_cells(size_t{5}, n_contig, domain, is_periodic, reversed)));
                EXPECT_TRUE(boundary_case1_cells(size_t{5}, n_contig, domain, is_periodic, none).empty());
                if (radius == 2)
                {
                    // case 2 applies above radius 2
                    EXPECT_TRUE(boundary_case2_cells(size_t{5}, radius, domain, is_periodic, split).empty());
                    continue;
                }
                const auto case2 = boundary_case2_cells(size_t{5}, radius, domain, is_periodic, whole);
                EXPECT_FALSE(case2.empty());
                EXPECT_TRUE(same_lca(5, case2, boundary_case2_cells(size_t{5}, radius, domain, is_periodic, split)));
                EXPECT_TRUE(same_lca(5, case2, boundary_case2_cells(size_t{5}, radius, domain, is_periodic, reversed)));
                EXPECT_TRUE(boundary_case2_cells(size_t{5}, radius, domain, is_periodic, none).empty());
            }
        }
    }

    namespace
    {
        // samurai::graduation() (as opposed to make_graduation() above) reads the graduation width
        // from mesh.cfg() and dispatches it through dispatch_static<1, 9>.
        //
        // The tag is built on holder(mesh) so that it owns its mesh: a plain field only points to
        // the mesh it was built on, which here is a local of this helper.
        auto make_graduation_width_test_tag(std::size_t graduation_width)
        {
            static constexpr std::size_t dim = 1;
            using box_t                      = Box<double, dim>;

            auto mesh_cfg = mesh_config<dim>().min_level(1).max_level(3).graduation_width(graduation_width);
            auto mesh     = mra::make_mesh(box_t{xt::zeros<double>({dim}), xt::ones<double>({dim})}, mesh_cfg);
            auto m        = holder(mesh);
            auto tag      = make_scalar_field<int>("tag", m);
            tag.fill(static_cast<int>(CellFlag::keep));
            return tag;
        }
    }

    // A graduation width of 0 means "no graduation constraint" and must not throw.
    TEST(graduation, width_zero_is_a_noop)
    {
        auto tag = make_graduation_width_test_tag(0);
        const xt::xtensor_fixed<int, xt::xshape<2, 1>> stencil{{1}, {-1}};
        EXPECT_NO_THROW(samurai::graduation(tag, stencil));
    }

    // A width beyond what dispatch_static<1, 9> is instantiated for must fail loudly
    // (std::out_of_range) instead of silently skipping the graduation step.
    TEST(graduation, width_above_dispatch_range_throws)
    {
        auto tag = make_graduation_width_test_tag(15);
        const xt::xtensor_fixed<int, xt::xshape<2, 1>> stencil{{1}, {-1}};
        EXPECT_THROW(samurai::graduation(tag, stencil), std::out_of_range);
    }

    // A single level is always graded: make_graduation returns before it reads the domain, so it
    // neither scans it for the periodic directions nor fails on an empty one.
    TEST(graduation, single_level_does_not_read_the_domain)
    {
        constexpr size_t dim = 2;
        const std::array<bool, dim> is_periodic{true, true};

        struct DummyMesh
        {
        };

        const std::vector<MPI_Subdomain<DummyMesh>> no_neighbours;

        CellList<dim> cl;
        for (int j = 0; j < 4; ++j)
        {
            cl[2][{j}].add_interval({0, 4});
        }
        const CellArray<dim> input{cl};
        CellArray<dim> ca = input;
        make_graduation(ca, CellArray<dim>{}, no_neighbours, is_periodic);
        EXPECT_EQ(ca, input);
    }

    // The overload taking a mesh reads the extent of the domain from the mesh: it must grade
    // across the periodic boundaries exactly as the overload that scans the domain.
    TEST(graduation, mesh_overload_wraps_the_periodic_directions)
    {
        constexpr size_t dim = 2;
        const Box<double, dim> box({0., 0.}, {1., 1.});
        const auto mesh = mra::make_mesh(box, mesh_config<dim>().min_level(2).max_level(6).periodic(true));
        using ca_t      = typename decltype(mesh)::ca_type;

        // level 2 everywhere but in the cell at the top-right corner, refined to level 6
        typename decltype(mesh)::cl_type cl;
        for (int j = 0; j < 4; ++j)
        {
            cl[2][{j}].add_interval({0, j == 3 ? 3 : 4});
        }
        for (int j = 48; j < 64; ++j)
        {
            cl[6][{j}].add_interval({48, 64});
        }
        const ca_t input{cl};

        ca_t from_mesh = input;
        make_graduation(from_mesh, mesh);

        ca_t from_scan = input;
        make_graduation(from_scan,
                        mesh.domain_pyramid(),
                        mesh.mpi_neighbourhood(),
                        mesh.periodicity(),
                        mesh.graduation_width(),
                        mesh.max_stencil_radius(),
                        mesh.neighbourhood_scope());

        ca_t not_periodic = input;
        make_graduation(not_periodic,
                        mesh.domain_pyramid(),
                        mesh.mpi_neighbourhood(),
                        std::array<bool, dim>{false, false},
                        mesh.graduation_width(),
                        mesh.max_stencil_radius(),
                        mesh.neighbourhood_scope());

        EXPECT_TRUE(is_graduated(from_mesh));
        EXPECT_EQ(from_mesh, from_scan);
        EXPECT_NE(from_mesh, not_periodic);
    }
}
