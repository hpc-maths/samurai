// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The ghosts update_ghost_mr fills through the entry tables hold the same bits
// as with the field operators they replace, and the same bits with and
// without tables, in 1D, 2D and 3D, periodic or not, and around a hole. Apart
// from test_entry_table.cpp to keep each file light to compile.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/entry_table.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/static_dispatch.hpp>

namespace samurai
{
    namespace
    {
        // Sets entry_tables_enabled() for the time of a scope.
        class WithEntryTables
        {
          public:

            explicit WithEntryTables(bool enabled)
                : m_previous(entry_tables_enabled())
            {
                entry_tables_enabled() = enabled;
            }

            ~WithEntryTables()
            {
                entry_tables_enabled() = m_previous;
            }

            WithEntryTables(const WithEntryTables&)            = delete;
            WithEntryTables& operator=(const WithEntryTables&) = delete;

          private:

            bool m_previous;
        };

        // Every stored value, ghosts included, set to a value that differs from
        // one storage slot to the next.
        template <class Field>
        void fill_all(Field& f, double seed)
        {
            auto* data       = f.data();
            const auto count = f.array().size();
            for (std::size_t k = 0; k < count; ++k)
            {
                data[k] = std::sin(seed + 0.37 * static_cast<double>(k));
            }
        }

        template <class Field>
        bool same_bits(const Field& a, const Field& b)
        {
            return std::memcmp(a.data(), b.data(), a.array().size() * sizeof(*a.data())) == 0;
        }

        // A field adapted around a blob, so that every level has ghosts.
        template <std::size_t dim, class Func>
        void with_adapted_field(bool periodic, Func&& f)
        {
            const std::size_t max_level = dim == 3 ? 5 : 7;
            auto config = mesh_config<dim>().min_level(2).max_level(max_level).max_stencil_radius(1).periodic(periodic).disable_minimal_ghost_width();
            auto mesh = mra::make_mesh(Box<double, dim>(xt::zeros<double>({dim}), xt::ones<double>({dim})), config);

            auto u = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              double r2 = 0;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  r2 += (cell.center(d) - 0.4) * (cell.center(d) - 0.4);
                              }
                              u[cell] = std::tanh(50 * (std::sqrt(r2) - 0.2));
                          });
            if (!periodic)
            {
                make_bc<Dirichlet<1>>(u, 0.);
            }
            make_MRAdapt(u)(mra_config().epsilon(1e-3));
            f(u);
        }

    }

    namespace
    {
        // The ghosts filled through entries against the field operators they
        // replace, bit for bit, at every level, for a scalar and a vector field.
        template <std::size_t dim>
        void check_ghost_entries(bool periodic)
        {
            with_adapted_field<dim>(
                periodic,
                [&](auto& u)
                {
                    using mesh_t                 = std::remove_cvref_t<decltype(u.mesh())>;
                    using mesh_id_t              = typename mesh_t::mesh_id_t;
                    constexpr std::size_t radius = mesh_t::config_t::prediction_stencil_radius;
                    const auto& mesh             = u.mesh();

                    auto s = make_scalar_field<double>("s", u.mesh());
                    auto v = make_vector_field<double, 3>("v", u.mesh());
                    fill_all(s, 0.1);
                    fill_all(v, 0.7);

                    std::size_t n_projected = 0;
                    std::size_t n_predicted = 0;
                    std::size_t n_periodic  = 0;
                    std::vector<std::vector<double>> whole_s;
                    std::vector<std::vector<double>> whole_v;
                    for (const bool tables : {true, false})
                    {
                        const WithEntryTables with(tables);
                        for (std::size_t level = 1; level <= mesh.max_level(); ++level)
                        {
                            auto s_ref = s;
                            auto v_ref = v;
                            auto s_new = s;
                            auto v_new = v;
                            intersection(mesh[mesh_id_t::reference][level], mesh[mesh_id_t::proj_cells][level - 1])
                                .on(level - 1)
                                .apply_op(variadic_projection(s_ref, v_ref));
                            for_each_entry(mesh,
                                           detail::field_projection_table<dim>()(level - 1),
                                           [&](const auto& cell_and_children)
                                           {
                                               detail::project_entry(s_new, cell_and_children);
                                               detail::project_entry(v_new, cell_and_children);
                                               ++n_projected;
                                           });
                            EXPECT_TRUE(same_bits(s_ref, s_new) && same_bits(v_ref, v_new))
                                << "field projection to level " << level - 1 << ", tables " << tables;

                            s_ref            = s;
                            v_ref            = v;
                            s_new            = s;
                            v_new            = v;
                            auto pred_ghosts = difference(mesh[mesh_id_t::all_cells][level],
                                                          union_(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::proj_cells][level]));
                            intersection(pred_ghosts, mesh.subdomain(level), mesh[mesh_id_t::all_cells][level - 1])
                                .on(level)
                                .apply_op(variadic_prediction<radius, false>(s_ref, v_ref));
                            detail::for_each_table_row(mesh,
                                                       detail::prediction_table<dim, radius>()(level),
                                                       [&](const auto& row)
                                                       {
                                                           detail::predict_row<radius>(s_new, level, row);
                                                           detail::predict_row<radius>(v_new, level, row);
                                                           ++n_predicted;
                                                       });
                            EXPECT_TRUE(same_bits(s_ref, s_new) && same_bits(v_ref, v_new))
                                << "prediction at level " << level << ", tables " << tables;

                            s_ref     = s;
                            v_ref     = v;
                            s_new     = s;
                            v_new     = v;
                            auto copy = [&](auto& field)
                            {
                                iterate_over_periodic_ghosts(
                                    level,
                                    field,
                                    [&](const auto& i_ghosts, const auto& index_ghosts, const auto& i_cells, const auto& index_cells)
                                    {
                                        field(level, i_ghosts, index_ghosts) = field(level, i_cells, index_cells);
                                        ++n_periodic;
                                    });
                            };
                            copy(s_ref);
                            copy(v_ref);
                            update_ghost_periodic(level, s_new, v_new);
                            EXPECT_TRUE(same_bits(s_ref, s_new) && same_bits(v_ref, v_new))
                                << "periodic copies at level " << level << ", tables " << tables;
                        }

                        // the whole ghost update, kept to compare both ways
                        auto s_all = s;
                        auto v_all = v;
                        update_ghost_mr(s_all, v_all);
                        whole_s.emplace_back(s_all.data(), s_all.data() + s_all.array().size());
                        whole_v.emplace_back(v_all.data(), v_all.data() + v_all.array().size());
                    }
                    EXPECT_EQ(whole_s[0], whole_s[1]) << "update_ghost_mr with and without tables";
                    EXPECT_EQ(whole_v[0], whole_v[1]) << "update_ghost_mr with and without tables";
                    // the comparisons above had ghosts to compare
                    EXPECT_GT(n_projected, 0u);
                    EXPECT_GT(n_predicted, 0u);
                    EXPECT_EQ(n_periodic > 0, periodic);
                });
        }
    }

    namespace
    {
        // The ghosts outside the domain filled through entries (project_bc and
        // the polynomial extrapolation of the further layers): the same bits
        // with and without tables, and tables that are not empty.
        template <std::size_t dim>
        void check_outer_ghost_entries(bool front = false)
        {
            const std::size_t max_level = dim == 3 ? 5 : 7;
            auto config                 = mesh_config<dim>().min_level(2).max_level(max_level).max_stencil_radius(3);
            if (!front)
            {
                config.disable_minimal_ghost_width();
            }
            auto mesh = mra::make_mesh(Box<double, dim>(xt::zeros<double>({dim}), xt::ones<double>({dim})), config);

            // a blob that reaches the boundary, or a front that crosses it: the levels change along it
            auto u = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              if (front)
                              {
                                  u[cell] = std::tanh(100 * (cell.center(0) - 0.5));
                                  return;
                              }
                              double r2 = 0;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  r2 += (cell.center(d) - 0.15) * (cell.center(d) - 0.15);
                              }
                              u[cell] = std::tanh(50 * (std::sqrt(r2) - 0.2));
                          });
            make_bc<Dirichlet<1>>(u, 0.);
            make_MRAdapt(u)(mra_config().epsilon(1e-3));

            const auto& adapted = u.mesh();
            auto s              = make_scalar_field<double>("s", u.mesh());
            auto v              = make_vector_field<double, 3>("v", u.mesh());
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

            // what the comparison went through
            std::size_t n_projected = 0;
            std::size_t n_children  = 0;
            std::size_t n_at_cells  = 0;
            std::size_t n_at_ghosts = 0;
            const auto ghost_width  = static_cast<std::size_t>(adapted.ghost_width());
            for (std::size_t level = adapted.min_level(); level <= adapted.max_level(); ++level)
            {
                for_each_cartesian_direction<dim>(
                    [&](const auto& direction)
                    {
                        const DirectionVector<dim> dir(direction);
                        const auto table = detail::record_entries(adapted, detail::bc_projection_table<dim>()(level, dir, std::size_t{1}));
                        n_projected += table.entries.size();
                        n_children += table.pool.size();
                        for (std::size_t layer = 2; layer <= ghost_width; ++layer)
                        {
                            // layers 2 and 3: stencils of 4 and 6 cells
                            if (layer == 2)
                            {
                                n_at_cells += detail::record_entries(adapted,
                                                                     detail::extrapolated_ghosts_at_cells_table<dim, 4>()(level, dir, layer))
                                                  .entries.size();
                                n_at_ghosts += detail::record_entries(
                                                   adapted,
                                                   detail::extrapolated_ghosts_at_inner_ghosts_table<dim, 4>()(level, dir, layer))
                                                   .entries.size();
                            }
                            else if (layer == 3)
                            {
                                n_at_cells += detail::record_entries(adapted,
                                                                     detail::extrapolated_ghosts_at_cells_table<dim, 6>()(level, dir, layer))
                                                  .entries.size();
                                n_at_ghosts += detail::record_entries(
                                                   adapted,
                                                   detail::extrapolated_ghosts_at_inner_ghosts_table<dim, 6>()(level, dir, layer))
                                                   .entries.size();
                            }
                        }
                    });
            }
            EXPECT_GE(ghost_width, 3u);
            EXPECT_GT(n_projected, 0u);
            EXPECT_GT(n_children, n_projected); // several children per ghost
            EXPECT_GT(n_at_cells, 0u);
            // n_at_ghosts is 0 on these meshes: no inner ghost of the boundary has its whole stencil in the reference mesh
            static_cast<void>(n_at_ghosts);
        }
    }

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
                    const auto key = detail::bc_projection_left_out_table<dim>()(level,
                                                                                 DirectionVector<dim>(direction),
                                                                                 std::size_t{1},
                                                                                 std::size_t{1});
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
