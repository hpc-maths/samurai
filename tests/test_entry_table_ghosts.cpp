// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The ghosts update_ghost_mr fills through the entry tables hold the same bits
// as with the field operators they replace, and the same bits with and
// without tables, in 1D and 2D, periodic or not, and around a hole. 3D is in
// test_entry_table_ghosts_3d.cpp, to keep each file light to compile.

#include <cmath>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/domain_builder.hpp>

#include "entry_table_ghost_test_utils.hpp"

namespace samurai
{
    using test::check_ghost_entries;
    using test::check_outer_ghost_entries;
    using test::fill_all;
    using test::WithEntryTables;

    TEST(entry_table, outer_ghosts_same_with_and_without_tables_1d)
    {
        check_outer_ghost_entries<1>();
    }

    TEST(entry_table, outer_ghosts_same_with_and_without_tables_2d)
    {
        check_outer_ghost_entries<2>();
        check_outer_ghost_entries<2>(true);
    }

    // On a domain with a hole, the ghosts the B.C. fills in other directions
    // are left out of project_bc and predict_bc: the tables give the same bits
    // as no table.
    TEST(entry_table, outer_ghosts_same_with_and_without_tables_hole)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        static constexpr std::size_t dim = 2;
        DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        domain.remove({0.25, 0.25}, {0.75, 0.75});
        auto config = mesh_config<dim>().min_level(4).max_level(6).max_stencil_radius(1).scaling_factor(1.).disable_args_parse();
        auto mesh   = mra::make_mesh(domain, config);

        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = std::tanh(100 * (cell.center(0) - 0.85));
                      });
        make_bc<Neumann<1>>(u, 0.);
        make_MRAdapt(u)(mra_config().epsilon(1e-3));

        const auto& adapted = u.mesh();
        ASSERT_FALSE(adapted.domain().is_box());

        auto s = make_scalar_field<double>("s", u.mesh());
        auto v = make_vector_field<double, 3>("v", u.mesh());
        make_bc<Dirichlet<1>>(s, 0.);
        make_bc<Dirichlet<1>>(v, 0., 0., 0.);
        fill_all(s, 0.1);
        fill_all(v, 0.7);

        std::vector<std::vector<double>> whole_s;
        std::vector<std::vector<double>> whole_v;
        for (const bool tables : {true, false})
        {
            const WithEntryTables with(tables);
            auto s_all = s;
            auto v_all = v;
            update_outer_ghosts(s_all, v_all);
            whole_s.emplace_back(s_all.data(), s_all.data() + s_all.array().size());
            whole_v.emplace_back(v_all.data(), v_all.data() + v_all.array().size());
        }
        EXPECT_EQ(whole_s[0], whole_s[1]);
        EXPECT_EQ(whole_v[0], whole_v[1]);

        // the keys carry the B.C. ghosts left out
        std::size_t n_projection = 0;
        for (std::size_t level = adapted.min_level() - 1; level < adapted.max_level(); ++level)
        {
            for_each_cartesian_direction<dim>(
                [&](const auto& direction)
                {
                    const auto key = detail::bc_projection_table<dim>()(level, direction, std::size_t{1}, std::size_t{1});
                    n_projection += detail::record_entries(adapted, key).entries.size();
                });
        }
        EXPECT_GT(n_projection, 0u);
    }

    TEST(entry_table, ghosts_same_as_field_operators_1d)
    {
        check_ghost_entries<1>(false);
        check_ghost_entries<1>(true);
    }

    TEST(entry_table, ghosts_same_as_field_operators_2d)
    {
        check_ghost_entries<2>(false);
        check_ghost_entries<2>(true);
    }

}
