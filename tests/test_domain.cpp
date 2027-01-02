// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#include <samurai/algorithm.hpp>
#include <samurai/amr/mesh.hpp>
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
                && &a.domain_face(a.max_level(), right) == &b.domain_face(b.max_level(), right);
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

    // The incomplete cells of a level are those of the domain that hold fewer finest cells than a whole cell.
    TEST(domain, incomplete_cells)
    {
        using mesh_t                    = MRMesh<mesh_config<2>>;
        constexpr std::size_t max_level = 4;
        typename mesh_t::cl_type cells;
        for (int j = 0; j < 24; ++j)
        {
            if (j >= 9 && j < 12)
            {
                cells[max_level][{j}].add_interval({0, 8}); // a hole, aligned along x only
                cells[max_level][{j}].add_interval({16, 37});
            }
            else
            {
                cells[max_level][{j}].add_interval({0, 37});
            }
        }
        const auto mesh = mra::make_mesh(cells, mesh_config<2>().min_level(0).max_level(max_level).disable_args_parse());

        EXPECT_TRUE(mesh.incomplete_domain_cells(max_level).empty());
        for (std::size_t level = 0; level < max_level; ++level)
        {
            const std::size_t delta = max_level - level;
            std::size_t expected    = 0;
            for_each_cell(mesh.domain(level),
                          [&](const auto& cell)
                          {
                              std::size_t nb_finest = 0;
                              for_each_cell(mesh.domain(),
                                            [&](const auto& finest)
                                            {
                                                nb_finest += (finest.indices[0] >> delta) == cell.indices[0]
                                                                  && (finest.indices[1] >> delta) == cell.indices[1]
                                                               ? 1
                                                               : 0;
                                            });
                              const bool incomplete = nb_finest < (std::size_t{1} << (2 * delta));
                              expected += incomplete ? 1 : 0;
                              EXPECT_EQ(find(mesh.incomplete_domain_cells(level), cell.indices) >= 0, incomplete)
                                  << "level " << level << ", cell " << cell.indices;
                          });
            EXPECT_GT(expected, 0);
            EXPECT_EQ(mesh.incomplete_domain_cells(level).nb_cells(), expected);
        }

        // none in a box of whole cells
        const auto box = make_test_mesh<2>();
        for (std::size_t level = 0; level <= box.max_level(); ++level)
        {
            EXPECT_TRUE(box.incomplete_domain_cells(level).empty());
        }
    }
}
