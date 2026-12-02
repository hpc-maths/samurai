// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The flux tables (schemes/fv/flux_based/flux_rows.hpp): a conservative non-linear flux-based scheme that
// asks for them gives, bit for bit, the result of the evaluation from the interface iterators, on meshes with
// level jumps in both orientations and both directions, domain boundaries, a domain with a hole, a stencil
// of 4 cells and, in 3D, the general path. The rows read from the intervals of a 2D mesh are the rows
// the set expressions give.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/arguments.hpp>
#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#include "entry_table_test_utils.hpp"
#include "flux_table_test_utils.hpp"
#include "test_common.hpp"

namespace samurai
{
    using namespace test;

    namespace
    {
        // The result of a scheme with and without the tables, and with the tables recorded from the set expressions
        template <std::size_t S, class Mesh>
        void expect_tables_same_as_legacy(Mesh& mesh, bool include_boundary)
        {
            using Field = VectorField<std::decay_t<Mesh>, double, 2>;
            auto input  = make_input<Field>(mesh, 0.31);

            auto legacy = make_test_scheme<Field, S>();
            legacy.include_boundary_fluxes(include_boundary);
            const auto expected = evaluate(legacy, input);

            auto tables = make_test_scheme<Field, S>();
            tables.include_boundary_fluxes(include_boundary);
            tables.use_flux_tables();
            expect_same_as_legacy(evaluate(tables, input), expected);

            // without the entry tables of the mesh, the rows are recorded for the call
            {
                const WithEntryTables without(false);
                expect_same_as_legacy(evaluate(tables, input), expected);
            }
        }

        template <std::size_t S, class Mesh>
        void expect_direct_rows_same_as_general(Mesh& mesh, bool include_boundary, bool expect_direct, bool expect_jump_runs = true)
        {
            constexpr std::size_t dim = std::decay_t<Mesh>::dim;
            using Field               = VectorField<std::decay_t<Mesh>, double, 2>;
            auto scheme               = make_test_scheme<Field, S>();
            for (std::size_t d = 0; d < dim; ++d)
            {
                const auto key = detail::make_flux_rows_key(d, scheme.flux_definition()[d].stencil, include_boundary);
                std::vector<detail::FluxRow<S>> direct;
                std::vector<detail::FluxRow<S>> general;
                const bool read_directly = key.record_direct(mesh, direct);
                key.record_general(mesh, general);
                EXPECT_EQ(read_directly, expect_direct) << "direction " << d;
                if (!read_directly)
                {
                    continue;
                }
                ASSERT_EQ(direct.size(), general.size()) << "direction " << d;
                std::size_t n_coarse_modes = 0;
                std::size_t n_boundary     = 0;
                for (const auto& row : direct)
                {
                    n_coarse_modes += (row.mode[0] != 0 || row.mode[1] != 0);
                    n_boundary += (row.cell[0] == detail::no_flux_cell || row.cell[1] == detail::no_flux_cell);
                }
                // the meshes of these tests have runs of level jumps along y, and boundaries when asked for
                if (d == 1 && expect_jump_runs && test::nb_processes() == 1)
                {
                    EXPECT_GT(n_coarse_modes, 0u);
                }
                if (!include_boundary)
                {
                    EXPECT_EQ(n_boundary, 0u);
                }
                else if (test::nb_processes() == 1) // a subdomain may not touch the boundary
                {
                    EXPECT_GT(n_boundary, 0u);
                }
                for (std::size_t k = 0; k < direct.size(); ++k)
                {
                    const auto& a = direct[k];
                    const auto& b = general[k];
                    EXPECT_EQ(a.len, b.len) << "row " << k << ", direction " << d;
                    EXPECT_EQ(a.stencil, b.stencil) << "row " << k << ", direction " << d;
                    EXPECT_EQ(a.cell, b.cell) << "row " << k << ", direction " << d;
                    EXPECT_EQ(a.factor, b.factor) << "row " << k << ", direction " << d;
                    EXPECT_EQ(a.h, b.h) << "row " << k << ", direction " << d;
                    EXPECT_EQ(a.mode, b.mode) << "row " << k << ", direction " << d;
                }
            }
        }
    }

    TEST(flux_tables, step)
    {
        EXPECT_EQ(detail::flux_row_step(0, 5), 5u);
        EXPECT_EQ(detail::flux_row_step(1, 5), 2u);
        EXPECT_EQ(detail::flux_row_step(2, 5), 3u);
        EXPECT_EQ(detail::flux_row_step(2, 0), 0u);
    }

    TEST(flux_tables, key_is_a_valid_entry_table_key)
    {
        detail::check_entry_table_key<detail::FluxRowsKey<2, 2>>();
        detail::check_entry_table_key<detail::FluxRowsKey<4, 3>>();
    }

    TEST(flux_tables, same_as_legacy_box_radius_1)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          ASSERT_GT(mesh.max_level(), mesh.min_level());
                          expect_tables_same_as_legacy<2>(mesh, true);
                          expect_tables_same_as_legacy<2>(mesh, false);
                      });
    }

    // a stencil of 4 cells: the y direction goes through the general path
    TEST(flux_tables, same_as_legacy_box_radius_2)
    {
        with_box_mesh(2,
                      [&](auto& mesh)
                      {
                          expect_tables_same_as_legacy<4>(mesh, true);
                      });
    }

    TEST(flux_tables, same_as_legacy_domain_with_hole)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        with_hole_mesh(1,
                       [&](auto& mesh)
                       {
                           ASSERT_FALSE(mesh.domain().is_box());
                           expect_tables_same_as_legacy<2>(mesh, true);
                           expect_tables_same_as_legacy<2>(mesh, false);
                       });
    }

    TEST(flux_tables, same_as_legacy_3d)
    {
        with_3d_mesh<3>(
            [&](auto& mesh)
            {
                ASSERT_GT(mesh.max_level(), mesh.min_level());
                expect_tables_same_as_legacy<2>(mesh, true);
            });
    }

    TEST(flux_tables, direct_rows_same_as_general_rows)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          expect_direct_rows_same_as_general<2>(mesh, true, true);
                          expect_direct_rows_same_as_general<2>(mesh, false, true);
                      });
        // for a stencil of 4 cells, only the direction x is simple
        with_box_mesh(2,
                      [&](auto& mesh)
                      {
                          using Field      = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto scheme      = make_test_scheme<Field, 4>();
                          const auto key_x = detail::make_flux_rows_key(0, scheme.flux_definition()[0].stencil, true);
                          const auto key_y = detail::make_flux_rows_key(1, scheme.flux_definition()[1].stencil, true);
                          std::vector<detail::FluxRow<4>> rows;
                          EXPECT_TRUE(key_x.record_direct(mesh, rows));
                          EXPECT_FALSE(key_y.record_direct(mesh, rows));
                      });
    }

    // the boundary of a domain that is not a rectangle is left to the general path, the interior is not
    TEST(flux_tables, direct_rows_domain_with_hole)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        with_hole_mesh(1,
                       [&](auto& mesh)
                       {
                           expect_direct_rows_same_as_general<2>(mesh, false, true, false);
                           expect_direct_rows_same_as_general<2>(mesh, true, false);
                       });
    }

    // the conditions of use: a scheme that is outside them gives the result of the iterators
    TEST(flux_tables, conditions_of_use)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          EXPECT_TRUE(detail::flux_tables_applicable<cfg>(mesh, 0));
                          EXPECT_FALSE(detail::flux_tables_applicable<cfg>(mesh, 1));
                          EXPECT_FALSE(detail::flux_tables_applicable<cfg>(mesh, -1));

                          auto input = make_input<Field>(mesh, 0.5);

                          // fluxes at finer levels
                          auto legacy               = make_test_scheme<Field, 2>();
                          legacy.finer_level_flux() = 1;
                          auto tables               = make_test_scheme<Field, 2>();
                          tables.finer_level_flux() = 1;
                          tables.use_flux_tables();
                          expect_same_as_legacy(evaluate(tables, input), evaluate(legacy, input));

                          // a non-conservative flux function
                          auto both = make_test_scheme<Field, 2>();
                          both.use_flux_tables();
                          for (std::size_t d = 0; d < 2; ++d)
                          {
                              both.flux_definition()[d].flux_function = both.flux_definition()[d].flux_function_as_conservative();
                          }
                          auto reference = make_test_scheme<Field, 2>();
                          expect_same_as_legacy(evaluate(both, input), evaluate(reference, input));

                          // a stencil larger than the ghost width of the mesh is left to the explicit application, which throws
                          using wide_cfg = FluxConfig<SchemeType::NonLinear, 6, Field, Field>;
                          EXPECT_FALSE(detail::flux_tables_applicable<wide_cfg>(mesh, 0));
                      });

        // a periodic direction
        auto config = mesh_config<2>().min_level(2).max_level(4).periodic(true).disable_args_parse();
        auto mesh   = mra::make_mesh(Box<double, 2>({0., 0.}, {1., 1.}), config);
        using Field = VectorField<decltype(mesh), double, 2>;
        using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
        EXPECT_FALSE(detail::flux_tables_applicable<cfg>(mesh, 0));
    }

    // the flux tables are not recorded while a mesh without the flag evaluates the scheme
    TEST(flux_tables, tables_are_cached_by_the_mesh)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field        = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto scheme        = make_test_scheme<Field, 2>();
                          const auto key     = detail::make_flux_rows_key(0, scheme.flux_definition()[0].stencil, true);
                          const auto& first  = mesh.entry_tables().get(key, mesh);
                          const auto& second = mesh.entry_tables().get(key, mesh);
                          EXPECT_EQ(&first, &second);
                          EXPECT_FALSE(first.entries.empty());

                          // another stencil, another boundary setting: another table
                          const auto no_boundary = detail::make_flux_rows_key(0, scheme.flux_definition()[0].stencil, false);
                          EXPECT_NE(&mesh.entry_tables().get(no_boundary, mesh), &first);
                      });
    }

    // the tables are decided per direction: the periodicity or the flux of one direction does not take the tables away from
    // the others, and the report says what each direction did
    TEST(flux_tables, decided_per_direction)
    {
        with_periodic_mesh({true, false},
                           [&](auto& mesh)
                           {
                               using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                               using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                               EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 0, 0), FluxTablesFallback::periodic_direction);
                               EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 0, 1), FluxTablesFallback::none);
                               EXPECT_FALSE(detail::flux_tables_applicable<cfg>(mesh, 0));
                               EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 1, 1), FluxTablesFallback::finer_level_flux);

                               auto input  = make_input<Field>(mesh, 0.5);
                               auto legacy = make_test_scheme<Field, 2>();
                               auto tables = make_test_scheme<Field, 2>();

                               // not requested: applicable in the second direction, but not used
                               expect_same_as_legacy(evaluate(tables, input), evaluate(legacy, input));
                               EXPECT_FALSE(tables.flux_tables_report(1).requested);
                               EXPECT_TRUE(tables.flux_tables_report(1).applicable);
                               EXPECT_FALSE(tables.flux_tables_report(1).used);
                               EXPECT_EQ(tables.flux_tables_report(1).reason, FluxTablesFallback::not_requested);

                               tables.use_flux_tables();
                               expect_same_as_legacy(evaluate(tables, input), evaluate(legacy, input));
                               EXPECT_FALSE(tables.flux_tables_report(0).used);
                               EXPECT_EQ(tables.flux_tables_report(0).reason, FluxTablesFallback::periodic_direction);
                               EXPECT_TRUE(tables.flux_tables_report(1).requested);
                               EXPECT_TRUE(tables.flux_tables_report(1).used);
                               EXPECT_EQ(tables.flux_tables_report(1).reason, FluxTablesFallback::none);
                           });

        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input  = make_input<Field>(mesh, 0.25);

                          // a non-conservative flux in the first direction only
                          auto mixed = make_test_scheme<Field, 2>();
                          mixed.use_flux_tables();
                          mixed.flux_definition()[0].flux_function = mixed.flux_definition()[0].flux_function_as_conservative();
                          auto reference                           = make_test_scheme<Field, 2>();
                          expect_same_as_legacy(evaluate(mixed, input), evaluate(reference, input));
                          EXPECT_EQ(mixed.flux_tables_report(0).reason, FluxTablesFallback::non_conservative_flux);
                          EXPECT_FALSE(mixed.flux_tables_report(0).used);
                          EXPECT_TRUE(mixed.flux_tables_report(1).used);

                          // a missing flux function: nothing is computed in this direction
                          auto missing = make_test_scheme<Field, 2>();
                          missing.use_flux_tables();
                          missing.flux_definition()[0].cons_flux_function = nullptr;
                          evaluate(missing, input);
                          EXPECT_EQ(missing.flux_tables_report(0).reason, FluxTablesFallback::no_flux_function);
                          EXPECT_TRUE(missing.flux_tables_report(1).used);

                          // the warning is printed once per direction and reason
                          auto warning = make_test_scheme<Field, 2>();
                          warning.use_flux_tables();
                          warning.finer_level_flux() = 1;
                          warning.warn_on_flux_tables_fallback();
                          testing::internal::CaptureStderr();
                          evaluate(warning, input);
                          evaluate(warning, input);
                          const std::string text = testing::internal::GetCapturedStderr();
                          std::size_t count      = 0;
                          for (auto at = text.find("runs without flux tables"); at != std::string::npos;
                               at      = text.find("runs without flux tables", at + 1))
                          {
                              ++count;
                          }
                          EXPECT_EQ(count, 2u) << text;
                          EXPECT_EQ(warning.flux_tables_report(0).reason, FluxTablesFallback::finer_level_flux);
                      });
    }
}
