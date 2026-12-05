#include <gtest/gtest.h>

#include <samurai/mr/mesh.hpp>

namespace samurai
{
    namespace
    {
        auto make_test_mesh()
        {
            static constexpr std::size_t dim = 2;
            const Box<double, dim> box({0., 0.}, {1., 1.});
            return mra::make_mesh(box, mesh_config<dim>().min_level(2).max_level(4));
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
}
