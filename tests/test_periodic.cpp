// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <array>
#include <set>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <xtensor/containers/xfixed.hpp>

#include <samurai/algorithm.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "entry_table_test_utils.hpp"

namespace samurai
{
    namespace
    {
        // A cell of a level, {x, y, z}, and a pair (periodic ghost, image).
        template <std::size_t dim>
        using cell_t = std::array<int, dim>;
        template <std::size_t dim>
        using cell_pair_t = std::pair<cell_t<dim>, cell_t<dim>>;

        template <std::size_t dim, class Index>
        cell_t<dim> make_cell(int x, const Index& index)
        {
            cell_t<dim> cell{x};
            for (std::size_t k = 1; k < dim; ++k)
            {
                cell[k] = index[k - 1];
            }
            return cell;
        }

        // The order in which the set algebra visits the cells: the last direction first, x last.
        template <std::size_t dim>
        bool traversal_less(const cell_t<dim>& a, const cell_t<dim>& b)
        {
            return std::lexicographical_compare(a.rbegin(), a.rend(), b.rbegin(), b.rend());
        }

        template <class LCA>
        auto cells_of(const LCA& lca)
        {
            std::set<cell_t<LCA::dim>> cells;
            for_each_interval(lca,
                              [&](std::size_t, const auto& i, const auto& index)
                              {
                                  for (int x = i.start; x < i.end; ++x)
                                  {
                                      cells.insert(make_cell<LCA::dim>(x, index));
                                  }
                              });
            return cells;
        }

        // The pairs a traversal of PeriodicBands reports, one per cell, in the order it reports them.
        template <std::size_t dim, class Traversal>
        auto reported_pairs(Traversal&& traversal)
        {
            std::vector<cell_pair_t<dim>> pairs;
            traversal(
                [&](const auto& i, const auto& index, const auto& i_image, const auto& index_image)
                {
                    EXPECT_EQ(i.size(), i_image.size());
                    for (int k = 0; k < static_cast<int>(i.size()); ++k)
                    {
                        pairs.emplace_back(make_cell<dim>(i.start + k, index), make_cell<dim>(i_image.start + k, index_image));
                    }
                });
            return pairs;
        }

        // The pairs (ghost of `ghosts`, image in `images`) of `level` along d, found cell by cell
        // from a scan of the domain, without PeriodicBands: the ghosts within the ghost width of
        // a face of the domain along d, and within the ghost width of the domain across the other
        // directions. The ghosts above the upper face come first, then those below the lower one,
        // each in the order of the set algebra.
        template <class Mesh, class CA>
        auto expected_pairs(const Mesh& mesh, const CA& ghosts, const CA& images, std::size_t level, std::size_t d)
        {
            constexpr std::size_t dim = Mesh::dim;
            const auto delta_l        = mesh.max_level() - level;
            const auto min_indices    = mesh.domain().min_indices();
            const auto max_indices    = mesh.domain().max_indices();
            const int ghost_width     = mesh.ghost_width();
            const int lower           = min_indices[d] >> delta_l;
            const int upper           = max_indices[d] >> delta_l;
            const int period          = (max_indices[d] - min_indices[d]) >> delta_l;

            const auto image_cells = cells_of(images[level]);
            std::vector<cell_pair_t<dim>> above;
            std::vector<cell_pair_t<dim>> below;
            for (const auto& ghost : cells_of(ghosts[level]))
            {
                bool near_the_domain = true;
                for (std::size_t k = 0; k < dim; ++k)
                {
                    near_the_domain = near_the_domain
                                   && (k == d
                                       || ((min_indices[k] >> delta_l) - ghost_width <= ghost[k]
                                           && ghost[k] < (max_indices[k] >> delta_l) + ghost_width));
                }
                if (!near_the_domain)
                {
                    continue;
                }
                auto image = ghost;
                if (upper <= ghost[d] && ghost[d] < upper + ghost_width)
                {
                    image[d] -= period;
                    if (image_cells.contains(image))
                    {
                        above.emplace_back(ghost, image);
                    }
                }
                else if (lower - ghost_width <= ghost[d] && ghost[d] < lower)
                {
                    image[d] += period;
                    if (image_cells.contains(image))
                    {
                        below.emplace_back(ghost, image);
                    }
                }
            }
            const auto by_ghost = [](const auto& a, const auto& b)
            {
                return traversal_less<dim>(a.first, b.first);
            };
            std::sort(above.begin(), above.end(), by_ghost);
            std::sort(below.begin(), below.end(), by_ghost);
            above.insert(above.end(), below.begin(), below.end());
            return above;
        }

        // Checks both traversals of the bands of `mesh`, with the reference cells of `other`,
        // against a scan, at every level and periodic direction. Returns the number of pairs.
        template <class Mesh>
        std::size_t expect_the_pairs_of_a_scan(const Mesh& mesh, const Mesh& other)
        {
            using mesh_id_t           = typename Mesh::mesh_id_t;
            constexpr std::size_t dim = Mesh::dim;
            const auto& mine          = mesh[mesh_id_t::reference];
            const auto& theirs        = other[mesh_id_t::reference];
            std::size_t n_pairs       = 0;
            for (std::size_t level = 0; level <= mesh.max_level(); ++level)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    const detail::PeriodicBands<Mesh> bands(mesh, level, d);
                    const auto ghosts_here = reported_pairs<dim>(
                        [&](auto&& f)
                        {
                            bands.for_each_ghost_with_image_in(theirs, f);
                        });
                    const auto ghosts_there = reported_pairs<dim>(
                        [&](auto&& f)
                        {
                            bands.for_each_ghost_of(theirs, f);
                        });
                    EXPECT_EQ(ghosts_here, expected_pairs(mesh, mine, theirs, level, d)) << "level " << level << ", direction " << d;
                    EXPECT_EQ(ghosts_there, expected_pairs(mesh, theirs, mine, level, d)) << "level " << level << ", direction " << d;
                    n_pairs += ghosts_here.size() + ghosts_there.size();
                }
            }
            return n_pairs;
        }
    }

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

        // the views of the former implementation, on the pairs of PeriodicBands (checked
        // against a scan of the domain by the periodic_bands tests)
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

    // PeriodicBands only spans the reference cells of its mesh across the other directions:
    // it must still find every pair (ghost, image) of a scan of the domain, in the same order.
    // At level 1 the domain is narrower than the ghost width.
    TYPED_TEST(dim_test, periodic_bands_on_a_domain_narrower_than_the_ghost_width)
    {
        static constexpr std::size_t dim = TypeParam::value;

        xt::xtensor_fixed<double, xt::xshape<dim>> min_corner, max_corner;
        min_corner.fill(-1);
        max_corner.fill(1);
        const Box<double, dim> box(min_corner, max_corner);
        const auto mesh = mra::make_mesh(box, mesh_config<dim>().min_level(1).max_level(1).periodic(true).max_stencil_size(6));
        ASSERT_GT(mesh.ghost_width(), 2);

        EXPECT_GT(expect_the_pairs_of_a_scan(mesh, mesh), 0);
    }

    // An adapted mesh on a rectangle, refined up to level 5 of 7: levels 6 and 7 hold no
    // reference cell.
    TEST(periodic_bands, adapted_mesh)
    {
        static constexpr std::size_t dim = 2;
        const Box<double, dim> box({0., 0.}, {2., 1.});
        const auto domain_mesh = mra::make_mesh(box, mesh_config<dim>().min_level(2).max_level(7).periodic(true));
        using mesh_t           = std::decay_t<decltype(domain_mesh)>;
        using mesh_id_t        = typename mesh_t::mesh_id_t;

        // level 2 everywhere but in the cell at the top-right corner, refined to level 5
        typename mesh_t::cl_type cl;
        for (int j = 0; j < 4; ++j)
        {
            cl[2][{j}].add_interval({0, j == 3 ? 7 : 8});
        }
        for (int j = 24; j < 32; ++j)
        {
            cl[5][{j}].add_interval({56, 64});
        }
        typename mesh_t::ca_type ca{cl};
        make_graduation(ca, domain_mesh);
        const mesh_t mesh(ca, domain_mesh);

        bool has_an_empty_level = false;
        for (std::size_t level = 0; level <= mesh.max_level(); ++level)
        {
            has_an_empty_level = has_an_empty_level || mesh[mesh_id_t::reference][level].empty();
        }
        EXPECT_TRUE(has_an_empty_level);
        EXPECT_GT(expect_the_pairs_of_a_scan(mesh, mesh), 0);
    }

    // The meshes of four ranks, each a strip of the domain, as with MPI: the bands of a strip
    // span its own reference cells across the strip, narrower than the domain, while its ghosts
    // and their images may belong to another strip, whose transverse range overlaps it partly
    // or not at all.
    TEST(periodic_bands, strips_of_the_domain)
    {
        static constexpr std::size_t dim = 2;
        constexpr std::size_t level      = 6;
        constexpr int n_cells            = 1 << level;
        constexpr int n_strips           = 4;
        constexpr int width              = n_cells / n_strips;
        const Box<double, dim> box({0., 0.}, {1., 1.});
        const auto domain_mesh = mra::make_mesh(box, mesh_config<dim>().min_level(level).max_level(level).periodic(true));
        using mesh_t           = std::decay_t<decltype(domain_mesh)>;
        using mesh_id_t        = typename mesh_t::mesh_id_t;

        for (std::size_t across = 0; across < dim; ++across)
        {
            std::vector<mesh_t> strips;
            for (int s = 0; s < n_strips; ++s)
            {
                typename mesh_t::cl_type cl;
                for (int j = 0; j < n_cells; ++j)
                {
                    if (across == 0)
                    {
                        cl[level][{j}].add_interval({width * s, width * (s + 1)});
                    }
                    else if (width * s <= j && j < width * (s + 1))
                    {
                        cl[level][{j}].add_interval({0, n_cells});
                    }
                }
                strips.emplace_back(cl, domain_mesh);
                // The strips inside the domain are narrower than it, so the bands are restricted (the
                // reference cells of the outer strips wrap around the periodic boundary).
                const auto& reference = strips.back()[mesh_id_t::reference][level];
                if (0 < s && s < n_strips - 1)
                {
                    EXPECT_LT(reference.max_indices()[across] - reference.min_indices()[across], n_cells) << "strip " << s;
                }
            }
            std::size_t n_pairs = 0;
            for (const auto& mine : strips)
            {
                for (const auto& theirs : strips)
                {
                    n_pairs += expect_the_pairs_of_a_scan(mine, theirs);
                }
            }
            EXPECT_GT(n_pairs, 0) << "strips across " << across;
        }
    }
}
