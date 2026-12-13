// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The flux tables (schemes/fv/flux_based/flux_rows.hpp): a conservative non-linear flux-based scheme that
// asks for them gives the result of the evaluation from the interface iterators, bit for bit in sequential and up
// to round-off with OpenMP (see expect_same_as_legacy), on meshes with level jumps in both orientations and both
// directions, domain boundaries, a domain with a hole, a stencil of 4 cells and in 3D.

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
            for (std::size_t d = 0; d < Field::dim; ++d)
            {
                EXPECT_TRUE(tables.flux_tables_report(d).used) << "direction " << d;
            }

            // without the entry tables of the mesh, the rows are recorded for the call
            {
                const WithEntryTables without(false);
                expect_same_as_legacy(evaluate(tables, input), expected);
            }
        }
    }

    TEST(flux_tables, step)
    {
        using enum detail::ReceivingCellMode;
        EXPECT_EQ(detail::flux_row_step(consecutive, 5), 5u);
        EXPECT_EQ(detail::flux_row_step(coarse_even, 5), 2u);
        EXPECT_EQ(detail::flux_row_step(coarse_odd, 5), 3u);
        EXPECT_EQ(detail::flux_row_step(coarse_odd, 0), 0u);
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

    // a stencil of 4 cells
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

    // Periodic directions: the interfaces through a periodic boundary, at the same level and at level jumps in both
    // orientations, receive their fluxes as in the legacy traversal, on uniform and adapted meshes
    template <std::size_t dim, std::size_t S>
    void expect_periodic_same_as_legacy(const std::array<bool, dim>& periodic, std::size_t min_level, std::size_t max_level)
    {
        with_periodic_ball_mesh<dim>(periodic,
                                     min_level,
                                     max_level,
                                     S / 2,
                                     [&](auto& mesh)
                                     {
                                         if (min_level < max_level)
                                         {
                                             ASSERT_GT(mesh.max_level(), mesh.min_level());
                                             for (std::size_t d = 0; d < dim; ++d)
                                             {
                                                 if (periodic[d])
                                                 {
                                                     ASSERT_TRUE(has_level_jump_across_boundary(mesh, d)) << "direction " << d;
                                                 }
                                             }
                                         }
                                         expect_tables_same_as_legacy<S>(mesh, true);
                                         expect_tables_same_as_legacy<S>(mesh, false);
                                     });
    }

    TEST(flux_tables, same_as_legacy_periodic_1d)
    {
        expect_periodic_same_as_legacy<1, 2>({true}, 5, 5);
        expect_periodic_same_as_legacy<1, 2>({true}, 2, 8);
        expect_periodic_same_as_legacy<1, 4>({true}, 2, 8);
    }

    TEST(flux_tables, same_as_legacy_periodic_2d)
    {
        expect_periodic_same_as_legacy<2, 2>({true, true}, 4, 4);
        expect_periodic_same_as_legacy<2, 2>({true, true}, 2, 6);
        expect_periodic_same_as_legacy<2, 2>({true, false}, 2, 6);
        expect_periodic_same_as_legacy<2, 2>({false, true}, 2, 6);
        expect_periodic_same_as_legacy<2, 4>({true, true}, 2, 6);
    }

    TEST(flux_tables, same_as_legacy_periodic_3d)
    {
        expect_periodic_same_as_legacy<3, 2>({true, true, true}, 3, 3);
        expect_periodic_same_as_legacy<3, 2>({true, true, true}, 2, 4);
        expect_periodic_same_as_legacy<3, 2>({true, false, true}, 2, 4);
    }

    // the conditions of use: a scheme that is outside them gives the result of the iterators
    TEST(flux_tables, conditions_of_use)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          for (std::size_t d = 0; d < 2; ++d)
                          {
                              EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 0, d), FluxTablesFallback::none);
                              EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 1, d), FluxTablesFallback::none);
                              EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, -1, d), FluxTablesFallback::none);
                          }
                          // the tables do not compute the fluxes at finer levels of a stencil of odd size
                          using odd_cfg = FluxConfig<SchemeType::NonLinear, 3, Field, Field>;
                          EXPECT_EQ(detail::flux_tables_fallback<odd_cfg>(mesh, 0, 0), FluxTablesFallback::none);
                          EXPECT_EQ(detail::flux_tables_fallback<odd_cfg>(mesh, 1, 0), FluxTablesFallback::finer_level_flux);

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
                          EXPECT_EQ(detail::flux_tables_fallback<wide_cfg>(mesh, 0, 0), FluxTablesFallback::stencil_too_large);
                      });

        // a periodic direction is no reason
        auto config = mesh_config<2>().min_level(2).max_level(4).periodic(true).disable_args_parse();
        auto mesh   = mra::make_mesh(Box<double, 2>({0., 0.}, {1., 1.}), config);
        using Field = VectorField<decltype(mesh), double, 2>;
        using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
        for (std::size_t d = 0; d < 2; ++d)
        {
            EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 0, d), FluxTablesFallback::none);
        }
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

    // the tables are decided per direction: the flux of one direction does not take the tables away from the others, and the
    // report says what each direction did
    TEST(flux_tables, decided_per_direction)
    {
        with_periodic_mesh({true, false},
                           [&](auto& mesh)
                           {
                               using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                               using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                               for (std::size_t d = 0; d < 2; ++d)
                               {
                                   EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 0, d), FluxTablesFallback::none);
                               }

                               auto input  = make_input<Field>(mesh, 0.5);
                               auto legacy = make_test_scheme<Field, 2>();
                               auto tables = make_test_scheme<Field, 2>();

                               // not requested: applicable, but not used
                               expect_same_as_legacy(evaluate(tables, input), evaluate(legacy, input));
                               EXPECT_FALSE(tables.flux_tables_report(1).requested);
                               EXPECT_TRUE(tables.flux_tables_report(1).applicable);
                               EXPECT_FALSE(tables.flux_tables_report(1).used);
                               EXPECT_EQ(tables.flux_tables_report(1).reason, FluxTablesFallback::not_requested);

                               tables.use_flux_tables();
                               expect_same_as_legacy(evaluate(tables, input), evaluate(legacy, input));
                               for (std::size_t d = 0; d < 2; ++d)
                               {
                                   EXPECT_TRUE(tables.flux_tables_report(d).requested);
                                   EXPECT_TRUE(tables.flux_tables_report(d).used);
                                   EXPECT_EQ(tables.flux_tables_report(d).reason, FluxTablesFallback::none);
                               }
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
                          for (std::size_t d = 0; d < 2; ++d)
                          {
                              warning.flux_definition()[d].flux_function = warning.flux_definition()[d].flux_function_as_conservative();
                          }
                          warning.warn_on_flux_tables_fallback();
                          testing::internal::CaptureStderr();
                          evaluate(warning, input);
                          evaluate(warning, input);
                          const std::string text = testing::internal::GetCapturedStderr();
                          EXPECT_EQ(count_fallback_warnings(text), 2u) << text;
                          EXPECT_EQ(warning.flux_tables_report(0).reason, FluxTablesFallback::non_conservative_flux);
                      });
    }
}
