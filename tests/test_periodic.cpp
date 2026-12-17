#include <gtest/gtest.h>

#include <xtensor/containers/xfixed.hpp>

#include <samurai/algorithm.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "entry_table_test_utils.hpp"

namespace samurai
{

    template <typename T>
    class dim_test : public ::testing::Test
    {
    };

    using dim_test_types = ::testing::
        Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 2>, std::integral_constant<std::size_t, 3>>;

    TYPED_TEST_SUITE(dim_test, dim_test_types, );

    template <class Mesh>
    auto init(Mesh& mesh)
    {
        double dx = mesh.cell_length(mesh.max_level());
        auto u    = make_scalar_field<double>("u", mesh);
        u.fill(0.);

        for_each_cell(mesh,
                      [&](auto& cell)
                      {
                          auto center   = cell.center();
                          double radius = std::floor(.2 / dx) * dx;

                          if (xt::all(xt::abs(center) <= radius))
                          {
                              u[cell] = 1;
                          }
                      });

        return u;
    }

    TYPED_TEST(dim_test, periodic)
    {
        static constexpr std::size_t dim = TypeParam::value;

        // Simulation parameters
        xt::xtensor_fixed<double, xt::xshape<dim>> min_corner, max_corner;
        min_corner.fill(-1);
        max_corner.fill(1);

        // Multiresolution parameters
        Box<double, dim> box(min_corner, max_corner);
        auto mesh_cfg   = samurai::mesh_config<dim>().min_level(3).max_level(6).periodic(true).graduation_width(1);
        auto mesh       = samurai::mra::make_mesh(box, mesh_cfg);
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;

        double dt = 1;
        double Tf = 2 / mesh.cell_length(mesh.max_level());
        double t  = 0.;

        auto u    = init(mesh);
        auto unp1 = make_scalar_field<double>("unp1", mesh);
        unp1.fill(0);

        auto MRadaptation = make_MRAdapt(u);
        auto mra_config   = samurai::mra_config();
        MRadaptation(mra_config);

        while (t != Tf)
        {
            MRadaptation(mra_config);

            t += dt;
            if (t > Tf)
            {
                dt += Tf - t;
                t = Tf;
            }

            update_ghost_mr(u);
            unp1.resize();
            for_each_interval(mesh[mesh_id_t::cells],
                              [&](std::size_t level, auto& i, auto& index)
                              {
                                  if constexpr (dim == 1)
                                  {
                                      unp1(level, i) = u(level, i - 1);
                                  }
                                  else
                                  {
                                      unp1(level, i, index) = u(level, i - 1, index - 1);
                                  }
                              });

            std::swap(u.array(), unp1.array());
        }
        auto u_init = init(mesh);

        ASSERT_EQ(u, u_init);
    }

    // update_tag_periodic merges each periodic ghost with its image as the
    // field views do: `ghosts |= images`, then `images |= ghosts`, each from
    // the values its right-hand side had before. At level 1 the domain has 2
    // cells per direction, fewer than the ghost width: a row of ghosts
    // overlaps its row of images, and the merge must not read the values it
    // has just written.
    TYPED_TEST(dim_test, periodic_tags_on_a_domain_narrower_than_the_ghost_width)
    {
        static constexpr std::size_t dim = TypeParam::value;

        xt::xtensor_fixed<double, xt::xshape<dim>> min_corner, max_corner;
        min_corner.fill(-1);
        max_corner.fill(1);
        const Box<double, dim> box(min_corner, max_corner);
        auto mesh_cfg           = samurai::mesh_config<dim>().min_level(1).max_level(1).periodic(true).max_stencil_size(6);
        auto mesh               = samurai::mra::make_mesh(box, mesh_cfg);
        using mesh_t            = decltype(mesh);
        using mesh_id_t         = typename mesh_t::mesh_id_t;
        const std::size_t level = 1;
        ASSERT_GT(mesh.ghost_width(), 2);

        // one bit per stored tag, so that each merge leaves a trace
        auto tag = make_scalar_field<int>("tag", mesh);
        for (std::size_t k = 0; k < tag.array().size(); ++k)
        {
            tag.data()[k] = 1 << (k % 30);
        }

        // the views of the former implementation
        auto expected = tag;
        for (std::size_t d = 0; d < dim; ++d)
        {
            const detail::PeriodicBands<mesh_t> bands(mesh, level, d);
            bands.for_each_ghost_with_image_in(mesh[mesh_id_t::reference],
                                               [&](const auto& i, const auto& index, const auto& i_image, const auto& index_image)
                                               {
                                                   expected(level, i, index) |= expected(level, i_image, index_image);
                                                   expected(level, i_image, index_image) |= expected(level, i, index);
                                               });
        }

        for (const bool tables : {true, false})
        {
            const test::WithEntryTables with(tables);
            auto merged = tag;
            update_tag_periodic(level, merged);
            EXPECT_EQ(merged.array(), expected.array()) << "tables " << tables;
        }
    }
}
