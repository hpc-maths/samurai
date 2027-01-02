// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>

#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/numeric/gauss_legendre.hpp>
#include <samurai/numeric/projection.hpp>
#include <samurai/uniform_mesh.hpp>

namespace samurai
{
    TEST(field, from_expr)
    {
        Box<double, 1> box{{0}, {1}};
        // auto mesh    = MRMesh<Config>(box, 3, 3);

        using Config = UniformConfig<1>;
        auto mesh    = UniformMesh<Config>(box, 3);

        auto u = make_scalar_field<double>("u", mesh);
        u.fill(1.);
        using field_t = decltype(u);
        field_t ue    = 5 + u;

        for_each_cell(mesh,
                      [&](auto cell)
                      {
                          EXPECT_EQ(ue[cell], 6);
                      });
    }

    TEST(field, copy_expr_from_non_const_lvalue)
    {
        Box<double, 1> box{{0}, {1}};
        using Config = UniformConfig<1>;
        auto mesh    = UniformMesh<Config>(box, 3);

        auto u = make_scalar_field<double>("u", mesh);
        u.fill(1.);
        auto expr     = 5 + u;
        auto copy     = expr;
        using field_t = decltype(u);
        field_t ue    = copy;

        for_each_cell(mesh,
                      [&](auto cell)
                      {
                          EXPECT_EQ(ue[cell], 6);
                      });
    }

    // An operator built from fields keeps the caller's value category: an lvalue
    // field is held by reference, an rvalue field is moved into the operator.
    TEST(field, operator_holds_lvalue_by_reference_and_moves_rvalue)
    {
        Box<double, 1> box{{0}, {1}};
        auto mesh = mra::make_mesh(box, mesh_config<1>().min_level(2).max_level(4));

        auto dest = make_scalar_field<double>("dest", mesh, 0.);
        auto src  = make_scalar_field<double>("src", mesh, 1.);

        const auto by_reference = projection(dest, src);
        EXPECT_EQ(&std::get<0>(by_reference.arguments()), &dest);
        EXPECT_EQ(&std::get<1>(by_reference.arguments()), &src);

        const auto* src_storage = src.data();
        const auto by_value     = projection(dest, std::move(src));
        EXPECT_EQ(&std::get<0>(by_value.arguments()), &dest);
        EXPECT_EQ(std::get<1>(by_value.arguments()).data(), src_storage);
    }

    TEST(field, copy_from_const)
    {
        Box<double, 1> box{{0}, {1}};
        using Config       = UniformConfig<1>;
        auto mesh          = UniformMesh<Config>(box, 3);
        const auto u_const = make_scalar_field<double>("uc", mesh, 1.);

        auto u = u_const;
        EXPECT_EQ(u.name(), u_const.name());
        EXPECT_TRUE(compare(u.array(), u_const.array()));
        EXPECT_EQ(u.mesh(), u_const.mesh());
        EXPECT_EQ(&(u.mesh()), &(u_const.mesh()));

        auto m              = holder(mesh);
        const auto u_const1 = make_scalar_field<double>("uc", m, 1.);
        auto u1             = u_const1;
        EXPECT_EQ(u1.name(), u_const1.name());
        EXPECT_TRUE(compare(u1.array(), u_const1.array()));
        EXPECT_EQ(u1.mesh(), u_const1.mesh());
    }

    TEST(field, copy_assignment)
    {
        Box<double, 1> box{{0}, {1}};
        using Config       = UniformConfig<1>;
        auto mesh1         = UniformMesh<Config>(box, 5);
        auto mesh2         = UniformMesh<Config>(box, 3);
        const auto u_const = make_scalar_field<double>("uc",
                                                       mesh1,
                                                       [](const auto& coords)
                                                       {
                                                           return coords[0];
                                                       });
        auto u             = make_scalar_field<double>("u",
                                           mesh2,
                                           [](const auto& coords)
                                           {
                                               return coords[0];
                                           });

        u = u_const;
        EXPECT_EQ(u.name(), u_const.name());
        EXPECT_TRUE(compare(u.array(), u_const.array()));
        EXPECT_EQ(u.mesh(), u_const.mesh());
        EXPECT_EQ(&(u.mesh()), &(u_const.mesh()));

        auto m1             = holder(mesh1);
        auto m2             = holder(mesh2);
        const auto u_const1 = make_scalar_field<double>("uc",
                                                        m1,
                                                        [](const auto& coords)
                                                        {
                                                            return coords[0];
                                                        });
        auto u1             = make_scalar_field<double>("u",
                                            m2,
                                            [](const auto& coords)
                                            {
                                                return coords[0];
                                            });
        u1                  = u_const1;
        EXPECT_EQ(u1.name(), u_const1.name());
        EXPECT_TRUE(compare(u1.array(), u_const1.array()));
        EXPECT_EQ(u1.mesh(), u_const1.mesh());
    }

    TEST(field, iterator)
    {
        CellList<2> cl;
        cl[1][{0}].add_interval({0, 2});
        cl[1][{0}].add_interval({4, 6});
        cl[2][{0}].add_interval({4, 8});

        auto mesh_cfg = mesh_config<2>().min_level(1).max_level(2);
        auto mesh     = mra::make_mesh(cl, mesh_cfg);
        auto field    = make_scalar_field<std::size_t>("u", mesh);

        std::size_t index = 0;
        for_each_cell(mesh,
                      [&](auto& cell)
                      {
                          field[cell] = index++;
                      });

        auto it = field.begin();
        EXPECT_TRUE(compare(*it, samurai::Array<std::size_t, 2>{0, 1}));
        it += 2;
        EXPECT_TRUE(compare(*it, samurai::Array<std::size_t, 4>{4, 5, 6, 7}));
        ++it;
        EXPECT_EQ(it, field.end());

        auto itr = field.rbegin();
        EXPECT_TRUE(compare(*itr, samurai::Array<std::size_t, 4>{4, 5, 6, 7}));
        itr += 2;
        EXPECT_TRUE(compare(*itr, samurai::Array<std::size_t, 2>{0, 1}));
        ++itr;
        EXPECT_EQ(itr, field.rend());
    }

    TEST(field, name)
    {
        Box<double, 1> box{{0}, {1}};
        using Config = UniformConfig<1>;
        auto mesh    = UniformMesh<Config>(box, 5);
        auto u       = make_scalar_field<double>("u", mesh);

        EXPECT_EQ(u.name(), "u");
        u.name() = "new_name";
        EXPECT_EQ(u.name(), "new_name");
    }

    TEST(field, equal_operator_scalar)
    {
        Box<double, 1> box{{0}, {1}};
        using Config = UniformConfig<1>;
        auto mesh    = UniformMesh<Config>(box, 5);
        auto u1      = make_scalar_field<double>("u", mesh, 1.0);
        auto u2      = make_scalar_field<double>("u", mesh, 1.0);
        auto u3      = make_scalar_field<double>("u", mesh, 2.0);

        EXPECT_TRUE(u1 == u2);
        EXPECT_FALSE(u1 != u2);
        EXPECT_FALSE(u1 == u3);
        EXPECT_TRUE(u1 != u3);

        auto v1 = make_scalar_field<int>("v", mesh, 1);
        auto v2 = make_scalar_field<int>("v", mesh, 1);
        auto v3 = make_scalar_field<int>("v", mesh, 2);

        EXPECT_TRUE(v1 == v2);
        EXPECT_FALSE(v1 != v2);
        EXPECT_FALSE(v1 == v3);
        EXPECT_TRUE(v1 != v3);
    }

    TEST(field, equal_operator_vector)
    {
        Box<double, 1> box{{0}, {1}};
        using Config = UniformConfig<1>;
        auto mesh    = UniformMesh<Config>(box, 5);
        auto u1      = make_vector_field<double, 3>("u", mesh, 1.0);
        auto u2      = make_vector_field<double, 3>("u", mesh, 1.0);
        auto u3      = make_vector_field<double, 3>("u", mesh, 2.0);

        EXPECT_TRUE(u1 == u2);
        EXPECT_FALSE(u1 != u2);
        EXPECT_FALSE(u1 == u3);
        EXPECT_TRUE(u1 != u3);

        auto v1 = make_vector_field<int, 3>("v", mesh, 1);
        auto v2 = make_vector_field<int, 3>("v", mesh, 1);
        auto v3 = make_vector_field<int, 3>("v", mesh, 2);

        EXPECT_TRUE(v1 == v2);
        EXPECT_FALSE(v1 != v2);
        EXPECT_FALSE(v1 == v3);
        EXPECT_TRUE(v1 != v3);
    }

    // Fields on different meshes compare unequal, and the comparison does not write to stdout (#570).
    TEST(field, equal_operator_different_meshes)
    {
        Box<double, 1> box({-1}, {1});
        auto mesh1 = mra::make_mesh(box, mesh_config<1>().min_level(2).max_level(6));
        auto mesh2 = mra::make_mesh(box, mesh_config<1>().min_level(2).max_level(5));
        auto u     = make_scalar_field<double>("u", mesh1, 1.);
        auto v     = make_scalar_field<double>("u", mesh2, 1.);

        testing::internal::CaptureStdout();
        const bool same       = (u == v);
        const std::string out = testing::internal::GetCapturedStdout();

        EXPECT_FALSE(same);
        EXPECT_EQ(out, "");
    }

    // The Gauss-Legendre overloads initialize each cell with the average of
    // the function over the cell. With 3 points the quadrature is exact for
    // x^2, whose average over [a, b) is (b^3 - a^3) / (3 (b - a)).
    TEST(field, init_with_gauss_legendre)
    {
        Box<double, 1> box{{0}, {1}};
        auto mesh = UniformMesh<UniformConfig<1>>(box, 2);

        const GaussLegendre<2> gl;
        auto u = make_scalar_field<double>(
            "u",
            mesh,
            [](const auto& x)
            {
                return x[0] * x[0];
            },
            gl);
        auto v = make_vector_field<double, 2>(
            "v",
            mesh,
            [](const auto& x)
            {
                return Array<double, 2>{x[0], x[0] * x[0]};
            },
            gl);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          const double a        = cell.corner(0);
                          const double b        = a + cell.length;
                          const double average2 = (b * b * b - a * a * a) / (3 * (b - a));
                          EXPECT_NEAR(u[cell], average2, 1e-14);
                          EXPECT_NEAR(v[cell][0], (a + b) / 2, 1e-14);
                          EXPECT_NEAR(v[cell][1], average2, 1e-14);
                      });
    }

    TEST(field, scalar_and_vector_field_concepts)
    {
        Box<double, 1> box{{0}, {1}};
        auto mesh = mra::make_mesh(box, mesh_config<1>().min_level(2).max_level(2));
        auto s    = make_scalar_field<double>("s", mesh);
        auto v1   = make_vector_field<double, 1>("v1", mesh);
        auto v3   = make_vector_field<double, 3>("v3", mesh);

        static_assert(scalar_field<decltype(s)> && !vector_field<decltype(s)>);
        static_assert(scalar_field<const decltype(s)&>);
        static_assert(vector_field<decltype(v1)> && !scalar_field<decltype(v1)>);
        static_assert(vector_field<decltype(v3)> && !scalar_field<decltype(v3)>);
        static_assert(!scalar_field<double> && !vector_field<double>);
    }

    namespace field_layout_cases
    {
        struct Kind
        {
        };

        struct InvalidKind
        {
            static constexpr Kind is_scalar{};
        };

        struct IntKind
        {
            static constexpr int is_scalar = 1;
        };

        struct RuntimeKind
        {
            static bool is_scalar; // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)
        };

        struct ScalarLike
        {
            static constexpr bool is_scalar = true;
        };

        struct VectorLike
        {
            static constexpr bool is_scalar = false;
        };
    }

    TEST(field, field_layout_concepts_need_a_constant_bool)
    {
        using namespace field_layout_cases;

        static_assert(!scalar_field<InvalidKind> && !vector_field<InvalidKind>);
        static_assert(!scalar_field<IntKind> && !vector_field<IntKind>);
        static_assert(!scalar_field<RuntimeKind> && !vector_field<RuntimeKind>);
        static_assert(scalar_field<ScalarLike> && !vector_field<ScalarLike>);
        static_assert(vector_field<const VectorLike&> && !scalar_field<VectorLike&&>);
    }

    // A VectorField has the same layout whatever its number of components, one included: an
    // interval view has shape (cells, components), and a component is read like a scalar field.
    template <class T>
    class vector_field_layout : public ::testing::Test
    {
    };

    using n_comps = ::testing::Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 3>>;
    TYPED_TEST_SUITE(vector_field_layout, n_comps, );

    TYPED_TEST(vector_field_layout, interval_views)
    {
        static constexpr std::size_t n_comp = TypeParam::value;
        static constexpr std::size_t level  = 3;

        Box<double, 1> box{{0}, {1}};
        auto mesh = mra::make_mesh(box, mesh_config<1>().min_level(level).max_level(level));
        auto v    = make_vector_field<double, n_comp>("v", mesh, 1.);
        auto s    = make_scalar_field<double>("s", mesh, 2.);

        using interval_t = typename decltype(v)::interval_t;
        const interval_t i{0, 1 << level};
        const auto n_cells = static_cast<std::size_t>(i.size());

        auto all = v(level, i);
        ASSERT_EQ(all.dimension(), 2);
        EXPECT_EQ(all.shape()[0], n_cells);
        EXPECT_EQ(all.shape()[1], n_comp);

        auto component_range = v(0, n_comp, level, i);
        ASSERT_EQ(component_range.dimension(), 2);
        EXPECT_EQ(component_range.shape()[0], n_cells);
        EXPECT_EQ(component_range.shape()[1], n_comp);

        for (std::size_t c = 0; c < n_comp; ++c)
        {
            auto comp = v(c, level, i);
            ASSERT_EQ(comp.dimension(), 1);
            EXPECT_EQ(comp.size(), n_cells);

            v(c, level, i) = (static_cast<double>(c) + 1.) * s(level, i);
            s(level, i)    = v(c, level, i) / (static_cast<double>(c) + 1.);
        }
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_EQ(s[cell], 2.);
                          for (std::size_t c = 0; c < n_comp; ++c)
                          {
                              EXPECT_EQ(v[cell][c], 2. * (static_cast<double>(c) + 1.));
                          }
                      });
    }
}
