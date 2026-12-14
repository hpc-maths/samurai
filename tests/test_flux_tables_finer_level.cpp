// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The flux tables with the fluxes at finer levels (finer_level_flux() != 0, schemes/fv/flux_based/flux_rows.hpp):
// a scheme that asks for the tables gives the result of the traversal of the interfaces, in 1D, 2D and 3D, for a
// scalar field and for a vector field, with Dirichlet conditions (WENO5 in test_flux_tables_finer_level_weno5.cpp) and
// on adapted meshes with level jumps, at max_level (-1) and a fixed number of levels finer.
//
// What is compared, and how:
// - A std::function flux with tables against the same scheme on the legacy traversal: the tables predict the stencil
//   values with the same code (FinerLevelPrediction), call the same flux on them and add the fine fluxes of an
//   interface and the contributions of a cell in the same order, so the values are equal bit for bit (up to round-off
//   with OpenMP, see expect_same_as_legacy).
// - A flux kernel from the tables against the same kernel on the legacy traversal: the kernel is inlined in two
//   different loops, where the compiler may contract a multiplication and an addition into a fused multiply-add
//   differently, so the values agree to round-off only (relative tolerance 1e-11).

#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#include "entry_table_test_utils.hpp"
#include "flux_table_test_utils.hpp"

namespace samurai
{
    using namespace test;

    namespace
    {
        // 1D mesh adapted around a front, with level jumps
        template <class Func>
        void with_1d_mesh(Func&& f)
        {
            auto config = mesh_config<1>().min_level(2).max_level(7).max_stencil_radius(2).disable_args_parse();
            auto mesh   = mra::make_mesh(Box<double, 1>({0.}, {1.}), config);
            auto u      = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              u[cell] = std::tanh(50 * (cell.center(0) - 0.4))
                                      + std::exp(-200 * (cell.center(0) - 0.8) * (cell.center(0) - 0.8));
                          });
            make_bc<Dirichlet<1>>(u, 0.);
            make_MRAdapt(u)(mra_config().epsilon(1e-3));
            f(u.mesh());
        }

    }

    TEST(flux_tables_finer_level, key_is_a_valid_entry_table_key)
    {
        detail::check_entry_table_key<detail::FinerFluxRowsKey<2, 2, 1>>();
        detail::check_entry_table_key<detail::FinerFluxRowsKey<6, 3, 2>>();
    }

    // The box of a prediction has the geometry of the prediction, built without its coefficients
    TEST(flux_tables_finer_level, box_is_the_geometry_of_the_prediction)
    {
        auto check = [](auto dim_, auto stencil_size_, auto radius_)
        {
            static constexpr std::size_t dim          = decltype(dim_)::value;
            static constexpr std::size_t stencil_size = decltype(stencil_size_)::value;
            static constexpr std::size_t radius       = decltype(radius_)::value;
            for (std::size_t d = 0; d < dim; ++d)
            {
                for (std::size_t delta_l = 1; delta_l <= 8; ++delta_l)
                {
                    SCOPED_TRACE(testing::Message() << "dim " << dim << ", stencil " << stencil_size << ", radius " << radius << ", d " << d
                                                    << ", delta_l " << delta_l);
                    const auto built_before = detail::finer_level_predictions_built().load();
                    const detail::FinerLevelBox<dim, stencil_size, radius> box(d, delta_l);
                    EXPECT_EQ(detail::finer_level_predictions_built().load(), built_before);
                    const detail::FinerLevelPrediction<dim, stencil_size, radius> prediction(d, delta_l);
                    EXPECT_EQ(detail::finer_level_predictions_built().load(), built_before + 1);
                    EXPECT_EQ(box.box_offset(), prediction.box_offset());
                    EXPECT_EQ(box.box_shape(), prediction.box_shape());
                    EXPECT_EQ(box.box_rows(), prediction.box_rows());
                    EXPECT_EQ(box.n_fine_fluxes(), std::size_t{1} << ((dim - 1) * delta_l));
                }
            }
        };
        using std::integral_constant;
        static_for<1, 4>::apply(
            [&](auto dim)
            {
                check(dim, integral_constant<std::size_t, 2>{}, integral_constant<std::size_t, 1>{});
                check(dim, integral_constant<std::size_t, 6>{}, integral_constant<std::size_t, 0>{});
                check(dim, integral_constant<std::size_t, 6>{}, integral_constant<std::size_t, 2>{});
            });
    }

    // The rows of the table of the direction d: a row of delta_l = 0 reads its stencil, with no box row in the pool; a row of
    // delta_l > 0 holds in the pool exactly the box_rows() first cells of the rows of its box, `expected_box_rows(d)`, and
    // the ranges of the rows follow one another in the pool.
    TEST(flux_tables_finer_level, pool_holds_the_box_rows_of_each_row)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto scheme = make_test_scheme<Field, 2>();
                          // The box of a prediction of radius 1 for a stencil of 2 cells: 4 coarse cells along the direction (the 2
                          // fine cells lie in the 2 coarse cells of the interface, each read with its 2 neighbours), and across it 3
                          // with delta_l = 1 (a child reads its parent and the 2 neighbours of it) and 5 beyond (a grandchild reads
                          // the neighbours of its parent, which reach 2 coarse cells further).
                          auto across = [](std::size_t delta_l) -> std::size_t
                          {
                              return delta_l == 1 ? 3 : 5;
                          };
                          for (const int finer_level_flux : finer_level_settings)
                          {
                              SCOPED_TRACE(testing::Message() << "finer_level_flux " << finer_level_flux);
                              expect_exact_box_rows<1>(mesh, scheme.flux_definition()[0].stencil, 0, finer_level_flux, across);
                              expect_exact_box_rows<1>(mesh,
                                                       scheme.flux_definition()[1].stencil,
                                                       1,
                                                       finer_level_flux,
                                                       [](std::size_t)
                                                       {
                                                           return std::size_t{4};
                                                       });
                          }
                      });
    }

    // A uniform mesh: every interface is at the max level, so its flux is computed at its own level and the result is the
    // one without fluxes at finer levels
    TEST(flux_tables_finer_level, uniform_mesh_at_max_level)
    {
        auto config = mesh_config<2>().min_level(5).max_level(5).max_stencil_radius(2).disable_args_parse();
        auto mesh   = mra::make_mesh(Box<double, 2>({0., 0.}, {1., 1.}), config);
        using Field = VectorField<decltype(mesh), double, 2>;
        using cfg   = FluxConfig<SchemeType::NonLinear, 4, Field, Field>;
        auto input  = make_input<Field>(mesh, 0.17);

        auto plain                = make_test_scheme<Field, 4>();
        const auto without        = evaluate(plain, input);
        auto legacy               = make_test_scheme<Field, 4>();
        legacy.finer_level_flux() = -1;
        auto tables               = make_test_scheme<Field, 4>();
        tables.finer_level_flux() = -1;
        tables.use_flux_tables();
        // equal bit for bit, up to the order of the atomic updates of the legacy application with OpenMP
        expect_same_as_legacy(evaluate(legacy, input), without);
        expect_same_as_legacy(evaluate(tables, input), without);
        expect_tables_used(tables);

        auto kernel               = make_flux_based_scheme<cfg>(TestKernel<4, 2>{});
        kernel.finer_level_flux() = -1;
        expect_same_up_to_round_off(evaluate(kernel, input), without);
        expect_tables_used(kernel);

        // every row of the tables has delta_l = 0 and reads its stencil
        for (std::size_t d = 0; d < 2; ++d)
        {
            const auto key    = detail::make_finer_flux_rows_key<1>(d, tables.flux_definition()[d].stencil, true, -1);
            const auto& table = mesh.entry_tables().get(key, mesh);
            EXPECT_TRUE(table.pool.empty());
            for (const auto& row : table.entries)
            {
                EXPECT_EQ(row.delta_l, 0);
                EXPECT_EQ(row.box_rows.count, 0);
            }
        }
    }

    // The coefficients of the predictions of a direction are built once per evaluation: never again to decide whether the
    // tables apply, nor to record a table, which needs the geometry of the boxes only
    TEST(flux_tables_finer_level, predictions_built_once_per_evaluation)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          auto input  = make_input<Field>(mesh, 0.23);
                          auto& built = detail::finer_level_predictions_built();

                          for (const int finer_level_flux : finer_level_settings)
                          {
                              SCOPED_TRACE(testing::Message() << "finer_level_flux " << finer_level_flux);
                              // one prediction per delta_l of the mesh, per direction
                              const std::size_t per_evaluation = 2 * detail::finer_level_max_delta(mesh, finer_level_flux);
                              ASSERT_GT(per_evaluation, 0);

                              auto kernel               = make_flux_based_scheme<cfg>(TestKernel<2, 2>{});
                              kernel.finer_level_flux() = finer_level_flux;
                              for (int call = 0; call < 3; ++call) // the first one records the tables, the others read them
                              {
                                  const auto before = built.load();
                                  evaluate(kernel, input);
                                  expect_tables_used(kernel);
                                  EXPECT_EQ(built.load() - before, per_evaluation) << "call " << call;
                              }
                              {
                                  const WithEntryTables without(false); // each call records the tables
                                  const auto before = built.load();
                                  evaluate(kernel, input);
                                  EXPECT_EQ(built.load() - before, per_evaluation);
                              }
                              // the traversal of the interfaces builds them once too, not once per level
                              kernel.use_flux_tables(false);
                              const auto before = built.load();
                              evaluate(kernel, input);
                              EXPECT_EQ(built.load() - before, per_evaluation);
                          }
                      });
    }

    // With a prediction stencil radius of 0 and at most 4 cells, the fluxes at finer levels copy the coarse stencil values:
    // the tables compute them too, for a stencil of any size, and hold no box row
    TEST(flux_tables_finer_level, copied_values)
    {
        with_box_mesh<0>(2,
                         [&](auto& mesh)
                         {
                             expect_tables_same_as_legacy_for_every_setting<2>(mesh);
                             expect_tables_same_as_legacy_for_every_setting<3>(mesh);
                             expect_tables_same_as_legacy_for_every_setting<4>(mesh);

                             using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                             auto scheme = make_test_scheme<Field, 3>();
                             for (std::size_t d = 0; d < 2; ++d)
                             {
                                 const auto key    = detail::make_finer_flux_rows_key<0>(d, scheme.flux_definition()[d].stencil, true, -1);
                                 const auto& table = mesh.entry_tables().get(key, mesh);
                                 EXPECT_TRUE(table.pool.empty());
#ifndef SAMURAI_WITH_MPI // a subdomain may hold the finest level only
                                 bool has_finer_rows = false;
                                 for (const auto& row : table.entries)
                                 {
                                     has_finer_rows = has_finer_rows || row.delta_l > 0;
                                 }
                                 EXPECT_TRUE(has_finer_rows);
#endif
                             }
                         });
    }

    TEST(flux_tables_finer_level, same_as_legacy_1d)
    {
        with_1d_mesh(
            [&](auto& mesh)
            {
                ASSERT_GT(mesh.max_level(), mesh.min_level());
                expect_tables_same_as_legacy_for_every_setting<2>(mesh);
                expect_tables_same_as_legacy_for_every_setting<4>(mesh);
            });
    }

    TEST(flux_tables_finer_level, same_as_legacy_2d_stencil_of_two_cells)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          ASSERT_GT(mesh.max_level(), mesh.min_level());
                          expect_tables_same_as_legacy_for_every_setting<2>(mesh);
                      });
    }

    TEST(flux_tables_finer_level, same_as_legacy_2d_stencil_of_four_cells)
    {
        with_box_mesh(2,
                      [&](auto& mesh)
                      {
                          expect_tables_same_as_legacy_for_every_setting<4>(mesh);
                      });
    }

    TEST(flux_tables_finer_level, same_as_legacy_domain_with_hole)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        with_hole_mesh(1,
                       [&](auto& mesh)
                       {
                           expect_tables_same_as_legacy_for_every_setting<2>(mesh);
                       });
    }

    // Periodic directions, with level jumps across the periodic boundary: the coarse boxes of the predictions read periodic ghosts
    TEST(flux_tables_finer_level, same_as_legacy_periodic)
    {
        for (const bool periodic_y : {true, false})
        {
            const std::array periodic{true, periodic_y};
            with_periodic_ball_mesh<2>(periodic,
                                       2,
                                       6,
                                       1,
                                       [&](auto& mesh)
                                       {
#ifndef SAMURAI_WITH_MPI // the cells across the periodic boundary may belong to other subdomains
                                           ASSERT_TRUE(has_level_jump_across_boundary(mesh, 0));
#endif
                                           expect_tables_same_as_legacy_for_every_setting<2>(mesh);
                                       });
            with_periodic_ball_mesh<2>(periodic,
                                       2,
                                       6,
                                       2,
                                       [&](auto& mesh)
                                       {
                                           expect_tables_same_as_legacy_for_every_setting<4>(mesh);
                                       });
        }
    }

    // A kernel that prepares its values gets each predicted value prepared on its own, from the tables as on the legacy traversal
    TEST(flux_tables_finer_level, prepared_kernel)
    {
        // The kernel of TestKernel on the squares of the values plus one, given by prepare()
        struct PreparedKernel : TestKernel<2, 2>
        {
            void prepare(std::size_t, const double* input, std::size_t n_cells, double* buffer) const
            {
                for (std::size_t k = 0; k < n_cells * 2; ++k)
                {
                    buffer[k] = input[k] * input[k] + 1.;
                }
            }
        };

        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          auto input  = make_input<Field>(mesh, 0.4);

                          auto prepared               = make_flux_based_scheme<cfg>(PreparedKernel{});
                          prepared.finer_level_flux() = -1;
                          const auto from_tables      = evaluate(prepared, input);
                          expect_tables_used(prepared);
                          prepared.use_flux_tables(false);
                          expect_same_up_to_round_off(from_tables, evaluate(prepared, input));
                      });
    }

    // What the tables do with the fluxes at finer levels, and why they fall back
    TEST(flux_tables_finer_level, report)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input  = make_input<Field>(mesh, 0.7);

                          // a std::function flux asks for them, a flux kernel by default
                          auto function               = make_test_scheme<Field, 2>();
                          function.finer_level_flux() = -1;
                          evaluate(function, input);
                          expect_fallback_in_every_direction(function, FluxTablesFallback::not_requested);
                          function.use_flux_tables();
                          function.warn_on_flux_tables_fallback();
                          testing::internal::CaptureStderr();
                          evaluate(function, input);
                          EXPECT_TRUE(testing::internal::GetCapturedStderr().empty());
                          expect_tables_used(function);

                          auto kernel = make_flux_based_scheme<FluxConfig<SchemeType::NonLinear, 2, Field, Field>>(TestKernel<2, 2>{});
                          kernel.finer_level_flux() = 2;
                          evaluate(kernel, input);
                          expect_tables_used(kernel);

                          // a stencil of odd size whose values are predicted: no path computes its fluxes at finer levels
                          using odd_cfg = FluxConfig<SchemeType::NonLinear, 3, Field, Field>;
                          EXPECT_EQ(detail::flux_tables_fallback<odd_cfg>(mesh, -1, 0), FluxTablesFallback::finer_level_flux);
                          EXPECT_EQ(detail::flux_tables_fallback<odd_cfg>(mesh, 0, 0), FluxTablesFallback::none);
                      });

        // the same stencil with copied values: the tables compute them
        with_box_mesh<0>(2,
                         [&](auto& mesh)
                         {
                             using Field   = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                             using odd_cfg = FluxConfig<SchemeType::NonLinear, 3, Field, Field>;
                             EXPECT_EQ(detail::flux_tables_fallback<odd_cfg>(mesh, -1, 0), FluxTablesFallback::none);
                         });

        // a periodic direction runs on the tables, as the others
        with_periodic_mesh({true, false},
                           [&](auto& mesh)
                           {
                               using Field               = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                               auto input                = make_input<Field>(mesh, 0.2);
                               auto legacy               = make_test_scheme<Field, 2>();
                               auto tables               = make_test_scheme<Field, 2>();
                               legacy.finer_level_flux() = -1;
                               tables.finer_level_flux() = -1;
                               tables.use_flux_tables();
                               expect_same_as_legacy(evaluate(tables, input), evaluate(legacy, input));
                               expect_tables_used(tables);
                           });

        // a prediction of radius 2 reads 4 coarse cells across the interface: beyond a ghost width of 2
        {
            auto config = mesh_config<2, 2>().min_level(2).max_level(5).max_stencil_radius(2).disable_args_parse();
            auto mesh   = mra::make_mesh(Box<double, 2>({0., 0.}, {1., 1.}), config);
            using Field = VectorField<decltype(mesh), double, 2>;
            using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
            ASSERT_EQ(mesh.cfg().ghost_width(), 2);
            for (std::size_t d = 0; d < 2; ++d)
            {
                EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 0, d), FluxTablesFallback::none);
                EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, -1, d), FluxTablesFallback::prediction_beyond_ghosts);
                EXPECT_EQ(detail::flux_tables_fallback<cfg>(mesh, 1, d), FluxTablesFallback::prediction_beyond_ghosts);
            }
            const auto predictions = detail::finer_level_predictions<cfg>(mesh, -1, 0);
            EXPECT_FALSE(detail::finer_level_boxes_within_ghosts(predictions, 0, 3));
            EXPECT_TRUE(detail::finer_level_boxes_within_ghosts(predictions, 0, 4));
        }
    }

    // A table per setting of the fluxes at finer levels, kept by the mesh
    TEST(flux_tables_finer_level, tables_are_cached_by_the_mesh)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field          = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto scheme          = make_test_scheme<Field, 2>();
                          const auto& stencil  = scheme.flux_definition()[0].stencil;
                          const auto max_level = detail::make_finer_flux_rows_key<1>(0, stencil, true, -1);
                          const auto one_level = detail::make_finer_flux_rows_key<1>(0, stencil, true, 1);
                          const auto& first    = mesh.entry_tables().get(max_level, mesh);
                          const auto& second   = mesh.entry_tables().get(max_level, mesh);
                          const auto& other    = mesh.entry_tables().get(one_level, mesh);
                          EXPECT_EQ(&first, &second);
                          EXPECT_NE(&first, &other);
                          EXPECT_FALSE(first.entries.empty());

                          // the interfaces below max_level have their fluxes at finer levels
                          bool has_finer_rows = false;
                          for (const auto& row : first.entries)
                          {
                              has_finer_rows = has_finer_rows || row.delta_l > 0;
                          }
                          EXPECT_TRUE(has_finer_rows);
                      });
    }
}
