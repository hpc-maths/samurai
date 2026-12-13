#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include <gtest/gtest.h>
#include <samurai/algorithm/graduation.hpp>
#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

namespace samurai
{

    TEST(domain_with_hole, substract_box)
    {
        static constexpr std::size_t dim = 2;

        std::size_t level = 3;
        auto mesh_cfg     = mesh_config<dim>().min_level(level).max_level(level);

        using Mesh      = decltype(mra::make_empty_mesh(mesh_cfg));
        using mesh_id_t = typename Mesh::mesh_id_t;
        using cl_t      = typename Mesh::cl_type;
        using lca_t     = typename Mesh::lca_type;
        using Box       = samurai::Box<double, dim>;

        const Box domain_box({-1., -1.}, {1., 1.});
        const Box hole_box({0.0, 0.0}, {0.2, 0.2});

        auto origin_point     = domain_box.min_corner();
        double scaling_factor = 0.2; // this value ensures that the hole is representable at level 0

        auto domain_lca = lca_t(level, domain_box, -1, scaling_factor);
        auto hole_lca   = lca_t(level, hole_box, origin_point, -1, scaling_factor);

        auto domain_with_hole_set = samurai::difference(domain_lca, hole_lca);

        cl_t domain_with_hole_cl(origin_point, scaling_factor);
        domain_with_hole_set(
            [&](const auto& interval, const auto& index_y)
            {
                domain_with_hole_cl[level][index_y].add_interval({interval});
            });

        auto mesh = samurai::mra::make_mesh(domain_with_hole_cl, mesh_cfg);

        EXPECT_EQ(mesh.nb_cells(mesh_id_t::cells), domain_lca.nb_cells() - hole_lca.nb_cells());
    }

    // The hole [0.25, 0.75)^2 is 4 x 4 cells of level 3 with a scaling factor of 1,
    // even though its side is not a multiple of the scaling factor.
    TEST(domain_builder, hole_with_given_scaling_factor)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        static constexpr std::size_t dim = 2;
        DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        domain.remove({0.25, 0.25}, {0.75, 0.75});

        auto mesh_cfg   = mesh_config<dim>().min_level(3).max_level(3).scaling_factor(1.).disable_args_parse();
        auto mesh       = mra::make_mesh(domain, mesh_cfg);
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;

        // the 8 x 8 cells of [0, 1)^2 at level 3, minus the 4 x 4 cells of the hole
        EXPECT_EQ(mesh.nb_cells(mesh_id_t::cells), 48);
    }

    // At the re-entrant corner of a hole, a coarse ghost can cover finer cells (so its outer ghosts
    // are extrapolated) and be in the reference mesh while its inner neighbour is not: it is only
    // there to compute the details of the finer cells on the other side of the corner. The
    // extrapolation of the second ghost layer read that inner neighbour: along y the ghost update
    // threw, along x the far ghost silently got a wrong value.
    //
    // The domain is [-2, 2)^2 with the hole [-1, 1)^2. With `transposed == false`, the mesh is at
    // level 5 above the hole, level 4 on its right and level 2 elsewhere, and the corner is crossed
    // along y. With `transposed == true`, i and j swap roles and the corner is crossed along x.
    void check_ghost_update_at_reentrant_corner(bool transposed)
    {
        static constexpr std::size_t dim = 2;
        using coords_t                   = xt::xtensor_fixed<int, xt::xshape<dim>>;

        DomainBuilder<dim> domain({-2., -2.}, {2., 2.});
        domain.remove({-1., -1.}, {1., 1.});

        // At level 2, the domain is [0, 16)^2 and the hole is [4, 12)^2.
        const std::size_t level = 2;
        auto mesh_cfg           = mesh_config<dim>().min_level(level).max_level(5).disable_args_parse();
        auto domain_mesh        = mra::make_mesh(domain, mesh_cfg);
        using Mesh              = decltype(domain_mesh);
        using mesh_id_t         = typename Mesh::mesh_id_t;

        // Level-2 indices (along, across): `along` is the direction in which the corner is crossed.
        auto at = [&](int along_i, int along_j)
        {
            return transposed ? coords_t{along_j, along_i} : coords_t{along_i, along_j};
        };
        auto level_of = [&](int i, int j) -> std::size_t
        {
            if (transposed)
            {
                std::swap(i, j);
            }
            if (j >= 12)
            {
                return 5;
            }
            if (i >= 12 && j >= 4)
            {
                return 4;
            }
            return level;
        };

        // The cells of domain_mesh are at level 5, so the mesh is built from the domain at level 2.
        typename Mesh::cl_type cl(domain_mesh.origin_point(), domain_mesh.scaling_factor());
        for_each_cell(domain_mesh.domain_pyramid()[level],
                      [&](const auto& cell)
                      {
                          const auto i         = cell.indices[0];
                          const auto j         = cell.indices[1];
                          const std::size_t l  = level_of(i, j);
                          const int refinement = 1 << (l - level);
                          for (int fine_j = j * refinement; fine_j < (j + 1) * refinement; ++fine_j)
                          {
                              cl[l][{fine_j}].add_interval({i * refinement, (i + 1) * refinement});
                          }
                      });
        typename Mesh::ca_type ca(cl, true);
        make_graduation(ca,
                        domain_mesh.domain_pyramid(),
                        domain_mesh.mpi_neighbourhood(),
                        domain_mesh.periodicity(),
                        domain_mesh.graduation_width(),
                        domain_mesh.max_stencil_radius());
        Mesh mesh(ca, domain_mesh);

        // The configuration: the ghost at(11, 12), just past the corner of the hole, covers finer
        // cells. It and the two ghosts before it, in the hole, are in the reference mesh. Its inner
        // neighbour at(11, 13) is not.
        auto in = [](const auto& lca, const coords_t& indices)
        {
            return find(lca, indices) >= 0;
        };
        ASSERT_TRUE(in(mesh.get_union()[level], at(11, 12)));
        ASSERT_FALSE(in(mesh[mesh_id_t::cells][level], at(11, 12)));
        ASSERT_TRUE(in(mesh[mesh_id_t::reference][level], at(11, 12)));
        ASSERT_TRUE(in(mesh[mesh_id_t::reference][level], at(11, 11)));
        ASSERT_TRUE(in(mesh[mesh_id_t::reference][level], at(11, 10)));
        ASSERT_FALSE(in(mesh[mesh_id_t::reference][level], at(11, 13)));

        // An affine field with an exact Dirichlet condition, known only on the leaves.
        auto exact = [](const auto& x)
        {
            return 2. * x[0] - 3. * x[1] + 1.;
        };
        const double grad_norm = std::sqrt(2. * 2. + 3. * 3.);
        auto u                 = make_scalar_field<double>("u", mesh, std::numeric_limits<double>::quiet_NaN());
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = exact(cell.center());
                      });
        make_bc<Dirichlet<1>>(u,
                              [&](const auto&, const auto&, const auto& coords)
                              {
                                  return exact(coords);
                              });
        ASSERT_NO_THROW(update_ghost_mr(u));

        for_each_cell(mesh[mesh_id_t::reference],
                      [&](const auto& cell)
                      {
                          EXPECT_FALSE(std::isnan(u[cell])) << cell;
                      });

        // The ghosts extrapolated from at(11, 12). The extrapolation skips the far ghost at(11, 10), so
        // its value comes from the other ghost updates, which are not exact for affine data near the
        // corner: hence a bound on the variation over two cells, not exactness.
        const double h = mesh.cell_length(level);
        for (const auto& indices : {at(11, 11), at(11, 10)})
        {
            const auto cell = mesh.get_cell(level, indices);
            EXPECT_LE(std::abs(u[cell] - exact(cell.center())), 2. * h * grad_norm) << cell;
        }
    }

    TEST(domain_builder, ghost_update_at_reentrant_corner_along_y)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        check_ghost_update_at_reentrant_corner(false);
    }

    TEST(domain_builder, ghost_update_at_reentrant_corner_along_x)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        check_ghost_update_at_reentrant_corner(true);
    }

    // mesh.domain_face(level, direction) is computed once from the domain and
    // carried over when the mesh adapts: it stays the cells of the domain
    // whose neighbour in that direction is outside the domain, around the hole
    // too, at every level.
    TEST(domain_builder, domain_faces_follow_the_domain)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        static constexpr std::size_t dim = 2;
        DomainBuilder<dim> domain({-2., -2.}, {2., 2.});
        domain.remove({-1., -1.}, {1., 1.});

        auto mesh_cfg = mesh_config<dim>().min_level(2).max_level(5).disable_args_parse();
        auto mesh     = mra::make_mesh(domain, mesh_cfg);
        using lca_t   = typename decltype(mesh)::lca_type;

        auto check = [&](const char* when)
        {
            for (std::size_t level = 0; level <= mesh.max_level(); ++level)
            {
                const auto& d = mesh.domain(level);
                for_each_cartesian_direction<dim>(
                    [&](const auto& direction)
                    {
                        const lca_t expected(difference(d, translate(d, -direction)));
                        EXPECT_TRUE(mesh.domain_face(level, direction) == expected)
                            << when << ", level " << level << ", direction " << direction[0] << " " << direction[1];
                    });
            }
        };
        check("built");

        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = std::tanh(20. * (cell.center(0) + cell.center(1)));
                      });
        u.get_bc().clear();
        make_bc<Dirichlet<1>>(u, 0.);
        auto adapt      = make_MRAdapt(u);
        auto mra_config = samurai::mra_config().epsilon(1e-3);
        adapt(mra_config);
        check("adapted");
    }

    // The ghosts outside a domain that is thinner than the ghost width somewhere: a slit one cell
    // wide, two squares one cell apart along the diagonal. The layers of ghosts filled by the B.C.,
    // by the polynomial extrapolation, by the projection of the B.C. and at the corners reach the
    // other side of the gap, where the cells of the domain are: the ghost update must leave them as
    // they are.
    namespace
    {
        using thin_mesh_t = MRMesh<mesh_config<2>>;
        using thin_cl_t   = thin_mesh_t::cl_type;

        double value_of(std::size_t level, int i, int j)
        {
            return 100. + i + 100. * j + 10000. * static_cast<double>(level);
        }

        // The cells of a mesh built from `cl` whose value the ghost update with the B.C. that
        // `set_bc` puts on the field changes, one per line, empty if none.
        template <class SetBc>
        std::string
        cells_changed_by_the_ghost_update(const thin_cl_t& cl, std::size_t min_level, std::size_t max_level, int stencil_radius, SetBc&& set_bc)
        {
            using mesh_id_t = thin_mesh_t::mesh_id_t;

            auto config = mesh_config<2>().min_level(min_level).max_level(max_level).max_stencil_radius(stencil_radius).disable_args_parse();
            auto mesh = mra::make_mesh(cl, config);

            auto u = make_scalar_field<double>("u", mesh, 0.);
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = value_of(cell.level, cell.indices[0], cell.indices[1]);
                          });
            set_bc(u);
            update_ghost_mr(u);

            std::ostringstream changed;
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              const double expected = value_of(cell.level, cell.indices[0], cell.indices[1]);
                              if (u[cell] != expected)
                              {
                                  changed << "level " << cell.level << " (" << cell.indices[0] << ", " << cell.indices[1]
                                          << "): " << u[cell] << " instead of " << expected << "\n";
                              }
                          });
            return changed.str();
        }

        // Level 4: the domain [0, 16)^2 without the column x = 8.
        thin_cl_t slit_one_cell_wide()
        {
            thin_cl_t cl;
            for (int y = 0; y < 16; ++y)
            {
                cl[4][{y}].add_interval({0, 8});
                cl[4][{y}].add_interval({9, 16});
            }
            return cl;
        }

        // Level 4: the squares [0, 8)^2 and [x, 16) x [y, 16). The corner (7, 7) of the first one
        // faces the second one along the diagonal.
        thin_cl_t two_squares(int x, int y)
        {
            thin_cl_t cl;
            for (int j = 0; j < 8; ++j)
            {
                cl[4][{j}].add_interval({0, 8});
            }
            for (int j = y; j < 16; ++j)
            {
                cl[4][{j}].add_interval({x, 16});
            }
            return cl;
        }

        // two_squares(8, 8) with the second square at level 3: its cell (4, 4) is the coarse cell
        // below the diagonal neighbour (8, 8) of the corner (7, 7) at level 4.
        thin_cl_t squares_touching_at_a_vertex_at_two_levels()
        {
            thin_cl_t cl;
            for (int j = 0; j < 8; ++j)
            {
                cl[4][{j}].add_interval({0, 8});
            }
            for (int j = 4; j < 8; ++j)
            {
                cl[3][{j}].add_interval({4, 8});
            }
            return cl;
        }

        // The slit of slit_one_cell_wide, with the left part refined to level 5: at level 4, the
        // cells on the left of the slit are ghosts of the union, those on its right are cells.
        thin_cl_t slit_with_a_refined_side()
        {
            thin_cl_t cl;
            for (int y = 0; y < 32; ++y)
            {
                cl[5][{y}].add_interval({0, 16});
            }
            for (int y = 0; y < 16; ++y)
            {
                cl[4][{y}].add_interval({9, 16});
            }
            return cl;
        }
    }

    TEST(thin_domain, a_slit_keeps_the_cells_across_it)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "a mesh built from a cell list is split between the ranks";
#endif
        // the ghosts of the second layer, filled by the polynomial extrapolation, are the cells
        // across the slit
        auto dirichlet = [](auto& u)
        {
            make_bc<Dirichlet<1>>(u, 0.);
        };
        auto neumann = [](auto& u)
        {
            make_bc<Neumann<1>>(u, 0.);
        };
        EXPECT_EQ(cells_changed_by_the_ghost_update(slit_one_cell_wide(), 4, 4, 2, dirichlet), "") << "Dirichlet<1>";
        EXPECT_EQ(cells_changed_by_the_ghost_update(slit_one_cell_wide(), 4, 4, 2, neumann), "") << "Neumann<1>";
    }

    TEST(thin_domain, a_diagonal_gap_keeps_the_cells_across_it)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "a mesh built from a cell list is split between the ranks";
#endif
        auto dirichlet = [](auto& u)
        {
            make_bc<Dirichlet<1>>(u, 0.);
        };
        // the diagonal ghost (9, 9) of the second layer
        EXPECT_EQ(cells_changed_by_the_ghost_update(two_squares(9, 9), 4, 4, 2, dirichlet), "") << "one cell apart";
        // the diagonal ghost (8, 8) of the first layer
        EXPECT_EQ(cells_changed_by_the_ghost_update(two_squares(8, 8), 4, 4, 2, dirichlet), "") << "touching at a vertex";
        // the coarse cell (4, 4) below the diagonal ghost (8, 8) of the first layer
        EXPECT_EQ(cells_changed_by_the_ghost_update(squares_touching_at_a_vertex_at_two_levels(), 3, 4, 2, dirichlet), "")
            << "touching at a vertex, at two levels";
        // the off-diagonal ghost (8, 9) of the first layer
        EXPECT_EQ(cells_changed_by_the_ghost_update(two_squares(8, 9), 4, 4, 2, dirichlet), "") << "one cell apart along y";
        // the diagonal ghost (11, 11) of the fourth layer, a mirror of the cell (4, 4)
        EXPECT_EQ(cells_changed_by_the_ghost_update(two_squares(11, 11), 4, 4, 4, dirichlet), "") << "three cells apart";
    }

    TEST(thin_domain, a_slit_with_a_refined_side_keeps_the_cells_across_it)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "a mesh built from a cell list is split between the ranks";
#endif
        // at level 4, the ghosts beyond the cells of the union on the left of the slit: from the
        // second layer on, filled by the polynomial extrapolation of the inner ghosts...
        auto dirichlet_1 = [](auto& u)
        {
            make_bc<Dirichlet<1>>(u, 0.);
        };
        // ... and, in the second layer, by the projection of the three layers of B.C. ghosts of level 5
        auto dirichlet_3 = [](auto& u)
        {
            make_bc<Dirichlet<3>>(u, 0.);
        };
        EXPECT_EQ(cells_changed_by_the_ghost_update(slit_with_a_refined_side(), 4, 5, 2, dirichlet_1), "") << "Dirichlet<1>";
        EXPECT_EQ(cells_changed_by_the_ghost_update(slit_with_a_refined_side(), 4, 5, 3, dirichlet_3), "") << "Dirichlet<3>";
    }
}
