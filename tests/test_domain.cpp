// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <samurai/algorithm.hpp>
#include <samurai/amr/mesh.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/mr/mesh.hpp>

namespace samurai
{
    namespace
    {
        template <std::size_t dim = 2>
        auto make_test_mesh()
        {
            xt::xtensor_fixed<double, xt::xshape<dim>> min_corner;
            xt::xtensor_fixed<double, xt::xshape<dim>> max_corner;
            min_corner.fill(0.);
            max_corner.fill(1.);
            const Box<double, dim> box(min_corner, max_corner);
            return mra::make_mesh(box, mesh_config<dim>().min_level(2).max_level(4));
        }

        // In a box, the cells of `set` must be exactly the cells of the domain
        // at `level` that are at the end of the domain along every non-zero
        // component of `direction`.
        template <class Mesh, class Set>
        void expect_box_end(const Mesh& mesh, std::size_t level, const DirectionVector<Mesh::dim>& direction, const Set& set)
        {
            static constexpr std::size_t dim = Mesh::dim;
            const auto& domain               = mesh.domain_pyramid()[level];

            std::array<int, dim> lo;
            std::array<int, dim> hi;
            lo.fill(std::numeric_limits<int>::max());
            hi.fill(std::numeric_limits<int>::min());
            for_each_cell(domain,
                          [&](const auto& cell)
                          {
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  lo[d] = std::min(lo[d], static_cast<int>(cell.indices[d]));
                                  hi[d] = std::max(hi[d], static_cast<int>(cell.indices[d]));
                              }
                          });

            std::size_t expected = 1;
            for (std::size_t d = 0; d < dim; ++d)
            {
                expected *= direction[d] == 0 ? static_cast<std::size_t>(hi[d] - lo[d] + 1) : 1;
            }
            EXPECT_EQ(set.nb_cells(), expected) << "direction " << direction;
            for_each_cell(set,
                          [&](const auto& cell)
                          {
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  if (direction[d] != 0)
                                  {
                                      EXPECT_EQ(static_cast<int>(cell.indices[d]), direction[d] > 0 ? hi[d] : lo[d])
                                          << "direction " << direction;
                                  }
                              }
                          });
        }

        template <std::size_t dim>
        void expect_every_face_and_corner()
        {
            const auto mesh = make_test_mesh<dim>();
            for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
            {
                for_each_cartesian_direction<dim>(
                    [&](const auto& direction)
                    {
                        expect_box_end(mesh, level, direction, mesh.domain_face(level, direction));
                    });
            }
            std::size_t n_corners = 0;
            for_each_diagonal_direction<dim>(
                [&](const auto& direction)
                {
                    expect_box_end(mesh, mesh.max_level(), direction, mesh.corner(direction));
                    ++n_corners;
                });
            EXPECT_EQ(n_corners, dim == 2 ? 4 : 20);
        }

        // Two meshes share their domain when their domain, corners and faces
        // are the very same objects.
        template <class Mesh>
        bool share_domain(const Mesh& a, const Mesh& b)
        {
            const DirectionVector<Mesh::dim> right{1, 0};
            const DirectionVector<Mesh::dim> corner{1, 1};
            return &a.domain_pyramid() == &b.domain_pyramid() && &a.corner(corner) == &b.corner(corner)
                && &a.domain_face(a.max_level(), right) == &b.domain_face(b.max_level(), right)
                && &a.direction_overlap(a.max_level(), right) == &b.direction_overlap(b.max_level(), right);
        }

        // The square or cubic domain of side 1, without the boxes of `removed`
        template <std::size_t dim>
        auto make_cut_mesh(const std::vector<Box<double, dim>>& removed, int stencil_radius = 2)
        {
            xt::xtensor_fixed<double, xt::xshape<dim>> min_corner;
            xt::xtensor_fixed<double, xt::xshape<dim>> max_corner;
            min_corner.fill(0.);
            max_corner.fill(1.);
            DomainBuilder<dim> domain(min_corner, max_corner);
            for (const auto& box : removed)
            {
                domain.remove(box);
            }
            auto config = mesh_config<dim>().min_level(4).max_level(5).max_stencil_radius(stencil_radius).scaling_factor(1.);
            return mra::make_mesh(domain, config.disable_args_parse());
        }

        // Domain::direction_overlap against its definition, cell by cell: a cell outside the domain is
        // in the overlap of a direction when it lies within the ghost width of a face in this direction
        // and of a face in another one.
        template <class Mesh>
        void expect_overlaps_of_definition(const Mesh& mesh)
        {
            static constexpr std::size_t dim = Mesh::dim;
            using indices_t                  = std::array<int, dim>;

            bool overlaps = false;
            for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
            {
                auto cells_of = [](const auto& set)
                {
                    std::set<indices_t> cells;
                    for_each_cell(set,
                                  [&](const auto& cell)
                                  {
                                      indices_t indices;
                                      std::copy(cell.indices.begin(), cell.indices.end(), indices.begin());
                                      cells.insert(indices);
                                  });
                    return cells;
                };
                const auto domain = cells_of(mesh.domain_pyramid()[level]);

                std::map<indices_t, int> nb_directions;
                std::vector<std::set<indices_t>> layers;
                for_each_cartesian_direction<dim>(
                    [&](const auto& direction)
                    {
                        auto& outside = layers.emplace_back();
                        for (auto cell : domain)
                        {
                            auto ghost = cell;
                            for (int layer = 1; layer <= mesh.ghost_width(); ++layer)
                            {
                                for (std::size_t d = 0; d < dim; ++d)
                                {
                                    ghost[d] = cell[d] + layer * direction[d];
                                }
                                if (domain.contains(ghost))
                                {
                                    if (layer == 1)
                                    {
                                        break; // not a cell of the face
                                    }
                                    continue;
                                }
                                outside.insert(ghost);
                            }
                        }
                        for (const auto& ghost : outside)
                        {
                            ++nb_directions[ghost];
                        }
                    });

                std::size_t k = 0;
                for_each_cartesian_direction<dim>(
                    [&](const auto& direction)
                    {
                        std::set<indices_t> expected;
                        for (const auto& ghost : layers[k])
                        {
                            if (nb_directions[ghost] > 1)
                            {
                                expected.insert(ghost);
                            }
                        }
                        EXPECT_EQ(cells_of(mesh.direction_overlap(level, direction)), expected)
                            << "level " << level << ", direction " << direction;
                        overlaps = overlaps || !expected.empty();
                        ++k;
                    });
            }
            EXPECT_TRUE(overlaps);
            EXPECT_TRUE(mesh.has_direction_overlaps());
        }
    }

    TEST(domain, shared_by_a_mesh_built_from_another)
    {
        auto mesh       = make_test_mesh();
        using mesh_t    = decltype(mesh);
        using mesh_id_t = typename mesh_t::mesh_id_t;

        mesh_t new_mesh(mesh[mesh_id_t::cells], mesh);
        EXPECT_TRUE(share_domain(new_mesh, mesh));

        mesh.swap(new_mesh);
        EXPECT_TRUE(share_domain(new_mesh, mesh));

        const mesh_t copy(mesh); // NOLINT(performance-unnecessary-copy-initialization)
        EXPECT_TRUE(share_domain(copy, mesh));
    }

    TEST(domain, unchanged_origin_and_scaling_keep_it_shared)
    {
        auto mesh = make_test_mesh();
        auto copy = mesh;

        copy.set_origin_point(mesh.origin_point());
        copy.set_scaling_factor(mesh.scaling_factor());
        EXPECT_TRUE(share_domain(copy, mesh));
    }

    TEST(domain, set_origin_point_copies_it)
    {
        auto mesh = make_test_mesh();
        auto copy = mesh;

        auto origin = mesh.origin_point();
        origin[0] += 1.;
        copy.set_origin_point(origin);

        EXPECT_FALSE(share_domain(copy, mesh));
        EXPECT_EQ(mesh.origin_point()[0], 0.);
        EXPECT_EQ(mesh.domain().origin_point()[0], 0.);
        EXPECT_EQ(copy.origin_point()[0], 1.);
        EXPECT_EQ(copy.domain().origin_point()[0], 1.);
        EXPECT_EQ(copy.domain_face(copy.max_level(), {1, 0}).origin_point()[0], 1.);
        EXPECT_EQ(copy.corner({1, 1}).origin_point()[0], 1.);
        EXPECT_EQ(mesh.corner({1, 1}).origin_point()[0], 0.);
        EXPECT_EQ(copy.domain(), mesh.domain());
    }

    TEST(domain, scale_domain_copies_it)
    {
        auto mesh = make_test_mesh();
        auto copy = mesh;

        copy.scale_domain(2.);

        EXPECT_FALSE(share_domain(copy, mesh));
        EXPECT_EQ(mesh.scaling_factor(), 1.);
        EXPECT_EQ(copy.scaling_factor(), 2.);
        EXPECT_EQ(copy.domain_face(copy.max_level(), {0, -1}).scaling_factor(), 2.);
        EXPECT_EQ(copy.corner({-1, 1}).scaling_factor(), 2.);
        EXPECT_EQ(mesh.corner({-1, 1}).scaling_factor(), 1.);
        EXPECT_EQ(copy.domain(), mesh.domain());
    }

    TEST(domain, box_like_copies_it)
    {
        auto mesh = make_test_mesh();
        auto copy = mesh;

        copy.box_like();

        EXPECT_FALSE(share_domain(copy, mesh));
        EXPECT_EQ(copy.domain(), mesh.domain());
    }

    TEST(domain, corners_and_faces_take_the_origin_and_scaling_of_the_domain)
    {
        static constexpr std::size_t dim = 2;
        const Box<double, dim> box({-1., 0.5}, {2., 2.});
        const auto mesh = mra::make_mesh(box, mesh_config<dim>().min_level(2).max_level(4).scaling_factor(0.25));

        const auto& origin = mesh.domain().origin_point();
        ASSERT_NE(origin[0], 0.);
        ASSERT_NE(mesh.scaling_factor(), 1.);
        for_each_diagonal_direction<dim>(
            [&](const auto& direction)
            {
                EXPECT_EQ(mesh.corner(direction).origin_point(), origin) << "direction " << direction;
                EXPECT_EQ(mesh.corner(direction).scaling_factor(), mesh.scaling_factor()) << "direction " << direction;
            });
        for_each_cartesian_direction<dim>(
            [&](const auto& direction)
            {
                EXPECT_EQ(mesh.domain_face(mesh.max_level(), direction).origin_point(), origin) << "direction " << direction;
                EXPECT_EQ(mesh.domain_face(mesh.max_level(), direction).scaling_factor(), mesh.scaling_factor()) << "direction " << direction;
            });
    }

    TEST(domain, bounding_indices_are_those_of_the_finest_level)
    {
        static constexpr std::size_t dim = 2;
        const Box<double, dim> box({-1., 0.5}, {2., 2.});
        const auto mesh = mra::make_mesh(box, mesh_config<dim>().min_level(2).max_level(5).scaling_factor(0.25));

        EXPECT_EQ(mesh.domain_min_indices(), mesh.domain().min_indices());
        EXPECT_EQ(mesh.domain_max_indices(), mesh.domain().max_indices());
        // 3 x 1.5 with cells of 0.25 at level 0, indexed from the origin of the box.
        const std::array<int, dim> min_indices{0, 0};
        const std::array<int, dim> max_indices{12 << 5, 6 << 5};
        EXPECT_EQ(mesh.domain_min_indices(), min_indices);
        EXPECT_EQ(mesh.domain_max_indices(), max_indices);

        // A mesh built from another one has the same bounds.
        using mesh_t    = std::decay_t<decltype(mesh)>;
        using mesh_id_t = typename mesh_t::mesh_id_t;
        mesh_t new_mesh(mesh[mesh_id_t::cells], mesh);
        EXPECT_EQ(new_mesh.domain_min_indices(), min_indices);
        EXPECT_EQ(new_mesh.domain_max_indices(), max_indices);

        // Changing the domain replaces it, possibly destroying the former one: the bounds read
        // before stay valid, and the new domain has the same.
        const auto min_before = new_mesh.domain_min_indices();
        new_mesh.box_like();
        new_mesh.set_scaling_factor(0.5);
        EXPECT_EQ(min_before, min_indices);
        EXPECT_EQ(new_mesh.domain_min_indices(), min_indices);
        EXPECT_EQ(new_mesh.domain_max_indices(), max_indices);
    }

    TEST(domain, periodic_shift_is_the_extent_of_the_domain_at_each_level)
    {
        static constexpr std::size_t dim = 2;
        // 3 x 1.5 with cells of 0.25 at level 0: 12 x 6 cells.
        const Box<double, dim> box({-1., 0.5}, {2., 2.});
        const auto mesh = mra::make_mesh(box, mesh_config<dim>().min_level(0).max_level(5).scaling_factor(0.25).periodic(true));

        const auto periods = mesh.level_periods();
        for (std::size_t level = 0; level <= mesh.max_level(); ++level)
        {
            const auto delta_l = mesh.max_level() - level;
            for (std::size_t d = 0; d < dim; ++d)
            {
                const auto extent = (mesh.domain().max_indices()[d] - mesh.domain().min_indices()[d]) >> delta_l;
                const auto shift  = mesh.periodic_shift(level, d);
                for (std::size_t k = 0; k < dim; ++k)
                {
                    EXPECT_EQ(shift[k], k == d ? extent : 0) << "level " << level << ", direction " << d;
                }
                EXPECT_EQ(periods[level][d], extent) << "level " << level << ", direction " << d;
            }
        }
        EXPECT_EQ(mesh.periodic_shift(0, 0)[0], 12);
        EXPECT_EQ(mesh.periodic_shift(0, 1)[1], 6);
    }

    TEST(domain, every_face_and_corner_2d)
    {
        expect_every_face_and_corner<2>();
    }

    TEST(domain, every_face_and_corner_3d)
    {
        expect_every_face_and_corner<3>();
    }

    TEST(domain, invalid_directions_throw)
    {
        const auto mesh   = make_test_mesh();
        const auto level  = mesh.max_level();
        using direction_t = DirectionVector<2>;
        for (const direction_t& direction : {
                 direction_t{0,  0},
                 direction_t{1,  1},
                 direction_t{2,  0},
                 direction_t{-1, 3}
        })
        {
            EXPECT_THROW(std::ignore = mesh.domain_face(level, direction), std::invalid_argument) << "direction " << direction;
            EXPECT_THROW(std::ignore = mesh.direction_overlap(level, direction), std::invalid_argument) << "direction " << direction;
        }
        for (const direction_t& direction : {
                 direction_t{0, 0 },
                 direction_t{1, 0 },
                 direction_t{0, -1},
                 direction_t{2, 1 }
        })
        {
            EXPECT_THROW(std::ignore = mesh.corner(direction), std::invalid_argument) << "direction " << direction;
        }
        try
        {
            std::ignore = mesh.corner(direction_t{2, 1});
            ADD_FAILURE() << "no exception";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_STREQ(e.what(), "Domain::corner: the direction {2, 1} must have components in {-1, 0, 1}, at least two of them non-zero");
        }
        try
        {
            std::ignore = mesh.domain_face(level, direction_t{1, 1});
            ADD_FAILURE() << "no exception";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_STREQ(e.what(), "Domain::face: the direction {1, 1} must be cartesian");
        }

        const auto mesh_1d = make_test_mesh<1>();
        EXPECT_THROW(std::ignore = mesh_1d.corner(DirectionVector<1>{1}), std::invalid_argument);
    }

    TEST(domain, no_direction_overlap_on_a_box_built_from_its_cells)
    {
        const auto box    = make_test_mesh();
        using mesh_t      = std::decay_t<decltype(box)>;
        const auto& cells = box[mesh_t::mesh_id_t::cells];
        const auto mesh   = mra::make_mesh(cells, mesh_config<2>().min_level(2).max_level(4));
        ASSERT_FALSE(mesh.domain().is_box());

        EXPECT_FALSE(box.has_direction_overlaps());
        EXPECT_FALSE(mesh.has_direction_overlaps());
        for (std::size_t level = 0; level <= mesh.max_level(); ++level)
        {
            for_each_cartesian_direction<2>(
                [&](const auto& direction)
                {
                    EXPECT_TRUE(mesh.direction_overlap(level, direction).empty());
                });
        }
    }

    TEST(domain, direction_overlaps_of_a_hole_a_corner_and_a_slit)
    {
        using box_t = Box<double, 2>;
        expect_overlaps_of_definition(make_cut_mesh<2>({
            box_t{{0.25, 0.25}, {0.75, 0.75}}
        }));
        expect_overlaps_of_definition(make_cut_mesh<2>({
            box_t{{0.5, 0.5}, {1., 1.}}
        }));

        // two cells wide at level 5: the layers of +x and -x overlap (DomainBuilder refuses it)
        using mesh_t = decltype(make_test_mesh());
        mesh_t::cl_type slit;
        for (int y = 0; y < 32; ++y)
        {
            slit[5][{y}].add_interval({0, 16});
            slit[5][{y}].add_interval({18, 32});
        }
        expect_overlaps_of_definition(mra::make_mesh(slit, mesh_config<2>().min_level(4).max_level(5).disable_args_parse()));
    }

    TEST(domain, direction_overlaps_3d)
    {
        using box_t = Box<double, 3>;
        expect_overlaps_of_definition(make_cut_mesh<3>({
            box_t{{0.25, 0.25, 0.25}, {0.75, 0.75, 0.75}}
        }));
    }

    TEST(domain, direction_overlaps_are_shared_and_follow_the_ghost_width)
    {
        const std::vector<Box<double, 2>> hole{
            Box<double, 2>{{0.25, 0.25}, {0.75, 0.75}}
        };
        auto mesh       = make_cut_mesh<2>(hole, 2);
        using mesh_t    = decltype(mesh);
        using mesh_id_t = typename mesh_t::mesh_id_t;
        const DirectionVector<2> right{1, 0};

        const mesh_t same_width(mesh[mesh_id_t::cells], mesh);
        EXPECT_EQ(&same_width.direction_overlap(5, right), &mesh.direction_overlap(5, right));

        const auto wider = make_cut_mesh<2>(hole, 3);
        auto changed     = mesh;
        changed.cfg()    = wider.cfg();
        const mesh_t other_width(mesh[mesh_id_t::cells], changed);
        ASSERT_NE(other_width.ghost_width(), mesh.ghost_width());
        EXPECT_EQ(other_width.direction_overlap(5, right), wider.direction_overlap(5, right));
        EXPECT_NE(other_width.direction_overlap(5, right), mesh.direction_overlap(5, right));
    }

    // The overlaps of a Domain always match its ghost width, and carry its geometry at every level.
    TEST(domain, direction_overlaps_of_a_domain_built_alone)
    {
        const std::vector<Box<double, 2>> hole{
            Box<double, 2>{{0.25, 0.25}, {0.75, 0.75}}
        };
        const auto mesh  = make_cut_mesh<2>(hole, 2);
        const auto wider = make_cut_mesh<2>(hole, 3);
        ASSERT_NE(mesh.ghost_width(), wider.ghost_width());
        using domain_t = Domain<std::decay_t<decltype(mesh.domain_pyramid())>>;

        auto cells = mesh.domain_pyramid();
        cells.set_origin_point({1., 2.});
        cells.set_scaling_factor(3.);
        domain_t domain(cells, mesh.max_level(), mesh.ghost_width());

        auto expect_overlaps_of = [&](const auto& expected)
        {
            EXPECT_EQ(domain.ghost_width(), expected.ghost_width());
            EXPECT_TRUE(domain.has_direction_overlaps());
            for (std::size_t level = 0; level <= domain_t::ca_type::max_size; ++level)
            {
                for_each_cartesian_direction<2>(
                    [&](const auto& direction)
                    {
                        const auto& overlap = domain.direction_overlap(level, direction);
                        EXPECT_TRUE(std::equal(overlap.cbegin(),
                                               overlap.cend(),
                                               expected.direction_overlap(level, direction).cbegin(),
                                               expected.direction_overlap(level, direction).cend()));
                        EXPECT_EQ(overlap.level(), level);
                        EXPECT_EQ(overlap.origin_point(), cells.origin_point());
                        EXPECT_EQ(overlap.scaling_factor(), cells.scaling_factor());
                    });
            }
        };
        expect_overlaps_of(mesh);
        // box_like() flags a box without looking at the cells: the overlaps do not read the flag
        domain.box_like(0, mesh.max_level());
        domain.set_ghost_width(wider.ghost_width());
        expect_overlaps_of(wider);
    }

    // Without a ghost width, a Domain has no outer layer; a negative one is refused and changes nothing.
    TEST(domain, ghost_width_of_a_domain_built_alone)
    {
        const auto mesh = make_cut_mesh<2>({
            Box<double, 2>{{0.25, 0.25}, {0.75, 0.75}}
        });
        const DirectionVector<2> right{1, 0};
        using domain_t = Domain<std::decay_t<decltype(mesh.domain_pyramid())>>;

        domain_t domain(mesh.domain_pyramid(), mesh.max_level());
        EXPECT_EQ(domain.ghost_width(), 0);
        EXPECT_FALSE(domain.has_direction_overlaps());
        EXPECT_EQ(domain.face(5, right), mesh.domain_face(5, right));

        domain.set_ghost_width(mesh.ghost_width());
        EXPECT_THROW(domain.set_ghost_width(-1), std::invalid_argument);
        EXPECT_EQ(domain.ghost_width(), mesh.ghost_width());
        EXPECT_EQ(domain.direction_overlap(5, right), mesh.direction_overlap(5, right));
        EXPECT_TRUE(domain.has_direction_overlaps());

        EXPECT_THROW(domain_t(mesh.domain_pyramid(), mesh.max_level(), -1), std::invalid_argument);
    }

    TEST(domain, sparse_cells_do_not_fill_their_bounding_box)
    {
        constexpr int far = 1 << 30;

        // the extent 2^31 does not fit in int
        LevelCellList<1> ends(30);
        ends[{}].add_interval({-far, -far + 1});
        ends[{}].add_interval({far - 1, far});
        EXPECT_FALSE(detail::fills_its_bounding_box(LevelCellArray<1>(ends)));

        // 2^30 cells in a box of 2^30 * 25080101 * 685 = 2^64 + 2^30 cells
        LevelCellList<3> corners(30);
        corners[{0, 0}].add_interval({0, far / 2});
        corners[{25080100, 684}].add_interval({far / 2, far});
        EXPECT_FALSE(detail::fills_its_bounding_box(LevelCellArray<3>(corners)));

        LevelCellList<2> box(30);
        box[{-1}].add_interval({0, far});
        box[{0}].add_interval({0, far});
        EXPECT_TRUE(detail::fills_its_bounding_box(LevelCellArray<2>(box)));
    }

    TEST(domain, a_direction_that_is_not_cartesian_is_refused_by_the_function_called)
    {
        const auto mesh    = make_test_mesh();
        const auto message = [](auto&& call) -> std::string
        {
            try
            {
                call();
            }
            catch (const std::invalid_argument& e)
            {
                return e.what();
            }
            return "";
        };
        const DirectionVector<2> none{0, 0};
        EXPECT_EQ(message(
                      [&]
                      {
                          std::ignore = mesh.direction_overlap(2, none);
                      }),
                  "Domain::direction_overlap: the direction {0, 0} must be cartesian");
        EXPECT_EQ(message(
                      [&]
                      {
                          std::ignore = mesh.domain_face(2, none);
                      }),
                  "Domain::face: the direction {0, 0} must be cartesian");
    }

    // The indices of the domain must fit in int at the max level. A domain of
    // two cells of level 0 has the interval end 2^31 at level 30.
    TEST(domain, too_large_for_the_max_level)
    {
        using config_t = mesh_config<1, default_config::prediction_stencil_radius, 30>;
        const Box<double, 1> two_cells({0.}, {2.});
        const auto config = config_t().min_level(0).max_level(30).scaling_factor(1.).disable_args_parse();

        // built at the max level, from a box or a DomainBuilder: the box does not fit
        EXPECT_THROW(std::ignore = mra::make_mesh(two_cells, config), std::overflow_error);
        EXPECT_THROW(std::ignore = mra::make_mesh(DomainBuilder<1>({0.}, {2.}), config), std::overflow_error);

        // built at level 1, then refined to the max level: the domain does not fit
        auto from_level_1 = config;
        from_level_1.start_level(1);
        EXPECT_THROW(std::ignore = amr::make_mesh(two_cells, from_level_1), std::overflow_error);

        // a single cell of level 0 has the interval end 2^30 at level 30
        EXPECT_NO_THROW(std::ignore = amr::make_mesh(Box<double, 1>({0.}, {1.}), from_level_1));
    }
}
