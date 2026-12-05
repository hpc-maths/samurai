// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Schemes with a flux kernel (schemes/fv/flux_based/flux_kernel_scheme.hpp and its algebra): a functor type in place of the
// std::function of a FluxDefinition. A scheme with a kernel gives the result of the scheme of the same flux
// function up to round-off, composes (`scalar * scheme`, sums, minus) and hides its kernel type on demand;
// a kernel that prepares its values is given them once per stored cell and direction; when the flux tables do not
// apply, the scheme runs the kernel through the std::function of a FluxBasedScheme.

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/arguments.hpp>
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
        constexpr double relative_tolerance = 1e-11;

        // The flux of flux_table_test_utils.hpp as a kernel
        template <std::size_t S, std::size_t n_comp>
        struct TestKernel
        {
            void operator()(std::size_t d, const std::array<const double*, S>& values, double h, double* flux) const
            {
                std::array<std::array<double, n_comp>, S> u;
                for (std::size_t s = 0; s < S; ++s)
                {
                    for (std::size_t c = 0; c < n_comp; ++c)
                    {
                        u[s][c] = values[s][c];
                    }
                }
                std::array<double, n_comp> result;
                test_flux<S, n_comp>(d, u, h, result);
                for (std::size_t c = 0; c < n_comp; ++c)
                {
                    flux[c] = result[c];
                }
            }
        };

        // A second flux: the upwind-like difference of the two cells of the interface
        template <std::size_t S, std::size_t n_comp>
        struct DifferenceKernel
        {
            void operator()(std::size_t, const std::array<const double*, S>& values, double h, double* flux) const
            {
                for (std::size_t c = 0; c < n_comp; ++c)
                {
                    flux[c] = 0.7 * h * (values[S / 2 - 1][c] - values[S / 2][c]);
                }
            }
        };

        template <class Field, std::size_t S>
        auto make_difference_scheme()
        {
            using cfg                = FluxConfig<SchemeType::NonLinear, S, Field, Field>;
            constexpr std::size_t nc = Field::n_comp;

            FluxDefinition<cfg> flux;
            static_for<0, Field::dim>::apply(
                [&](auto integral_constant_d)
                {
                    static constexpr std::size_t d = decltype(integral_constant_d)::value;
                    flux[d].cons_flux_function     = [](FluxValue<cfg>& f, const StencilData<cfg>& data, const StencilValues<cfg>& values)
                    {
                        for (std::size_t c = 0; c < nc; ++c)
                        {
                            f[c] = 0.7 * data.cell_length * (values[S / 2 - 1][c] - values[S / 2][c]);
                        }
                    };
                });
            return make_flux_based_scheme(flux);
        }

        // The flux of the squared values plus one, computed by the kernel: the result of PreparedKernel when the
        // values it reads are prepared one cell at a time, after the prediction of the fluxes at finer levels.
        template <std::size_t S, std::size_t n_comp>
        struct SquaringKernel
        {
            void operator()(std::size_t d, const std::array<const double*, S>& values, double h, double* flux) const
            {
                std::array<std::array<double, n_comp>, S> squared;
                std::array<const double*, S> pointers;
                for (std::size_t s = 0; s < S; ++s)
                {
                    for (std::size_t c = 0; c < n_comp; ++c)
                    {
                        squared[s][c] = values[s][c] * values[s][c] + 1.;
                    }
                    pointers[s] = squared[s].data();
                }
                TestKernel<S, n_comp>{}(d, pointers, h, flux);
            }
        };

        // The kernel reads the values prepared by prepare(): the square of the stored values plus one. It counts its calls.
        template <std::size_t S, std::size_t n_comp>
        struct PreparedKernel : TestKernel<S, n_comp>
        {
            std::size_t* n_calls;
            std::size_t* n_cells;

            void prepare(std::size_t, const double* input, std::size_t cells, double* buffer) const
            {
                ++*n_calls;
                *n_cells = cells;
                for (std::size_t k = 0; k < cells * n_comp; ++k)
                {
                    buffer[k] = input[k] * input[k] + 1.;
                }
            }
        };

        template <class Field, std::size_t S>
        auto kernel_scheme()
        {
            using cfg = FluxConfig<SchemeType::NonLinear, S, Field, Field>;
            return make_flux_based_scheme<cfg>(TestKernel<S, Field::n_comp>{});
        }

        template <class Values>
        double max_relative_difference(const Values& a, const Values& b)
        {
            EXPECT_EQ(a.size(), b.size());
            double scale = 0;
            double diff  = 0;
            for (std::size_t k = 0; k < a.size() && k < b.size(); ++k)
            {
                scale = std::max(scale, std::abs(b[k]));
                diff  = std::max(diff, std::abs(a[k] - b[k]));
            }
            return diff / std::max(scale, 1e-300);
        }

        // A kernel with a formula for each direction known at compile time, and one for a direction known at run time: both
        // count their calls, so that a test sees which one the scheme calls.
        template <std::size_t S, std::size_t n_comp>
        struct DirectionKernel : TestKernel<S, n_comp>
        {
            std::array<std::size_t, 3>* compile_time_calls;
            std::size_t* run_time_calls;

            template <std::size_t d>
            void operator()(flux_direction<d>, const std::array<const double*, S>& values, double h, double* flux) const
            {
                ++(*compile_time_calls)[d];
                TestKernel<S, n_comp>::operator()(d, values, h, flux);
            }

            void operator()(std::size_t d, const std::array<const double*, S>& values, double h, double* flux) const
            {
                ++*run_time_calls;
                TestKernel<S, n_comp>::operator()(d, values, h, flux);
            }
        };

        template <class Field, class Mesh>
        Field make_field(Mesh& mesh, double seed)
        {
            return make_input<Field>(mesh, seed);
        }
    }

    // The scheme of a kernel gives the scheme of the flux function, on meshes with jumps, boundaries, a stencil of 4 cells
    // and in 3D
    TEST(flux_kernel_scheme, same_as_flux_function)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input  = make_field<Field>(mesh, 0.2);
                          auto legacy = make_test_scheme<Field, 2>();
                          auto typed  = kernel_scheme<Field, 2>();
                          EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);

                          // without the boundary fluxes
                          legacy.include_boundary_fluxes(false);
                          typed.include_boundary_fluxes(false);
                          EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);
                      });
        with_box_mesh(2,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input  = make_field<Field>(mesh, 0.4);
                          auto legacy = make_test_scheme<Field, 4>();
                          auto typed  = kernel_scheme<Field, 4>();
                          EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);
                      });
        with_3d_mesh<3>(
            [&](auto& mesh)
            {
                using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                auto input  = make_field<Field>(mesh, 0.6);
                auto legacy = make_test_scheme<Field, 2>();
                auto typed  = kernel_scheme<Field, 2>();
                EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);
            });
    }

    TEST(flux_kernel_scheme, domain_with_hole)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        with_hole_mesh(1,
                       [&](auto& mesh)
                       {
                           using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                           auto input  = make_field<Field>(mesh, 0.8);
                           auto legacy = make_test_scheme<Field, 2>();
                           auto typed  = kernel_scheme<Field, 2>();
                           EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);
                       });
    }

    // A scalar field, and a scalar-to-vector difference, go through the same loop
    TEST(flux_kernel_scheme, scalar_field)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = ScalarField<std::decay_t<decltype(mesh)>, double>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          auto u      = make_scalar_field<double>("u", mesh);
                          fill_all(u, 0.9);
                          u.ghosts_updated() = true;

                          FluxDefinition<cfg> flux;
                          static_for<0, 2>::apply(
                              [&](auto integral_constant_d)
                              {
                                  static constexpr std::size_t d = decltype(integral_constant_d)::value;
                                  flux[d].cons_flux_function = [](FluxValue<cfg>& f, const StencilData<cfg>&, const StencilValues<cfg>& v)
                                  {
                                      f = 0.5 * (v[0] * v[0] + v[1] * v[1]) + static_cast<double>(d) * v[0];
                                  };
                              });
                          auto legacy = make_flux_based_scheme(flux);

                          auto kernel = [](std::size_t d, const std::array<const double*, 2>& v, double, double* f)
                          {
                              f[0] = 0.5 * (v[0][0] * v[0][0] + v[1][0] * v[1][0]) + static_cast<double>(d) * v[0][0];
                          };
                          auto typed = make_flux_based_scheme<cfg>(kernel);
                          expect_same_as_legacy(evaluate(typed, u), evaluate(legacy, u));
                      });
    }

    // The tables of the mesh, or the rows recorded for the call, give the same bits
    TEST(flux_kernel_scheme, same_bits_with_and_without_entry_tables)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field            = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input             = make_field<Field>(mesh, 0.1);
                          auto typed             = kernel_scheme<Field, 2>();
                          const auto with_tables = evaluate(typed, input);
                          const WithEntryTables without(false);
                          EXPECT_EQ(evaluate(typed, input), with_tables);
                      });
    }

    TEST(flux_kernel_scheme, scalar_times_scheme_and_sums)
    {
        with_box_mesh(
            1,
            [&](auto& mesh)
            {
                using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                auto input  = make_field<Field>(mesh, 0.3);

                auto typed_a  = kernel_scheme<Field, 2>();
                using cfg     = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                auto typed_b  = make_flux_based_scheme<cfg>(DifferenceKernel<2, 2>{});
                auto legacy_a = make_test_scheme<Field, 2>();
                auto legacy_b = make_difference_scheme<Field, 2>();

                // the type of the composed scheme keeps the kernels
                static_assert(std::is_same_v<std::decay_t<decltype((2.5 * typed_a).kernel())>, ScaledFluxKernel<TestKernel<2, 2>, 2>>);
                static_assert(std::is_same_v<std::decay_t<decltype((typed_a + typed_b).kernel())>,
                                             SumFluxKernel<TestKernel<2, 2>, DifferenceKernel<2, 2>, 2>>);

                auto scaled_typed  = 2.5 * typed_a;
                auto scaled_legacy = 2.5 * legacy_a;
                EXPECT_LT(max_relative_difference(evaluate(scaled_typed, input), evaluate(scaled_legacy, input)), relative_tolerance);
                EXPECT_EQ(scaled_typed.name(), scaled_legacy.name());

                // the legacy sum of two schemes of this type does not compile, so compare with the sum of the results
                auto sum_typed    = typed_a + typed_b;
                auto sum_expected = evaluate(legacy_a, input);
                const auto second = evaluate(legacy_b, input);
                for (std::size_t k = 0; k < sum_expected.size(); ++k)
                {
                    sum_expected[k] += second[k];
                }
                EXPECT_LT(max_relative_difference(evaluate(sum_typed, input), sum_expected), relative_tolerance);
                EXPECT_EQ(sum_typed.name(), typed_a.name() + " + " + typed_b.name());

                auto minus_typed  = -typed_b;
                auto minus_legacy = -legacy_b;
                EXPECT_LT(max_relative_difference(evaluate(minus_typed, input), evaluate(minus_legacy, input)), relative_tolerance);

                // nested compositions
                auto combined_typed = 0.5 * typed_a + (-typed_b);
                auto combined       = evaluate(0.5 * legacy_a, input);
                const auto minus_b  = evaluate(-legacy_b, input);
                for (std::size_t k = 0; k < combined.size(); ++k)
                {
                    combined[k] += minus_b[k];
                }
                EXPECT_LT(max_relative_difference(evaluate(combined_typed, input), combined), relative_tolerance);
            });
    }

    // A scheme with a kernel is an operator of an OperatorSum, with a scheme of another type
    TEST(flux_kernel_scheme, operator_sum)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field   = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input    = make_field<Field>(mesh, 0.7);
                          auto typed    = kernel_scheme<Field, 2>();
                          auto function = make_difference_scheme<Field, 2>();

                          auto sum = make_operator_sum(typed, function);

                          auto v_typed    = evaluate(typed, input);
                          auto v_function = evaluate(function, input);
                          auto u          = input;
                          auto v          = sum(u);
                          std::vector<double> v_sum(v.data(), v.data() + v.array().size());
                          for (std::size_t k = 0; k < v_sum.size(); ++k)
                          {
                              v_typed[k] += v_function[k];
                          }
                          EXPECT_LT(max_relative_difference(v_sum, v_typed), relative_tolerance);
                      });
    }

    // The erased scheme has one type, whatever the kernel, and gives the bits of the scheme it comes from
    TEST(flux_kernel_scheme, type_erasure)
    {
        with_box_mesh(
            1,
            [&](auto& mesh)
            {
                using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                auto input  = make_field<Field>(mesh, 0.5);

                auto typed_a = kernel_scheme<Field, 2>();
                auto typed_b = make_flux_based_scheme<cfg>(DifferenceKernel<2, 2>{});
                auto scaled  = 2. * typed_b;

                auto erased_a = erase_flux_kernel(typed_a);
                auto erased_b = erase_flux_kernel(typed_b);
                auto erased_c = erase_flux_kernel(scaled);
                static_assert(std::is_same_v<decltype(erased_a), decltype(erased_b)>);
                static_assert(std::is_same_v<decltype(erased_a), decltype(erased_c)>);

                // a container of schemes with different kernels
                std::vector<decltype(erased_a)> schemes{erased_a, erased_b, erased_c};
                EXPECT_EQ(evaluate(schemes[0], input), evaluate(typed_a, input));
                EXPECT_EQ(evaluate(schemes[1], input), evaluate(typed_b, input));
                EXPECT_EQ(evaluate(schemes[2], input), evaluate(scaled, input));

                // the settings follow
                typed_a.set_name("a");
                typed_a.include_boundary_fluxes(false);
                auto erased_named = erase_flux_kernel(typed_a);
                EXPECT_EQ(erased_named.name(), "a");
                EXPECT_FALSE(erased_named.include_boundary_fluxes());
                EXPECT_EQ(evaluate(erased_named, input), evaluate(typed_a, input));

                // an erased scheme composes, through its kernel as a function
                auto sum_erased = erased_a + erased_b;
                typed_a.include_boundary_fluxes(true);
                auto sum_reference = kernel_scheme<Field, 2>() + typed_b;
                EXPECT_LT(max_relative_difference(evaluate(erase_flux_kernel(sum_reference), input), evaluate(sum_reference, input)),
                          relative_tolerance);
                EXPECT_LT(max_relative_difference(evaluate(sum_erased, input), evaluate(sum_reference, input)), relative_tolerance);
            });
    }

    // prepare() is called once per application of a direction, on the whole storage of the input, and the kernel
    // reads what it wrote
    TEST(flux_kernel_scheme, prepare_hook)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          auto input  = make_field<Field>(mesh, 0.25);

                          std::size_t n_calls = 0;
                          std::size_t n_cells = 0;
                          PreparedKernel<2, 2> kernel{{}, &n_calls, &n_cells};
                          auto prepared = make_flux_based_scheme<cfg>(kernel);

                          // the flux of the squared values, by a scheme without a prepare
                          auto squared = input;
                          for (std::size_t k = 0; k < squared.array().size(); ++k)
                          {
                              squared.data()[k] = input.data()[k] * input.data()[k] + 1.;
                          }
                          auto reference = kernel_scheme<Field, 2>();

                          EXPECT_EQ(evaluate(prepared, input), evaluate(reference, squared));
                          EXPECT_EQ(n_calls, 2u); // one per direction
                          EXPECT_EQ(n_cells * 2, input.array().size());

                          // through the std::function when the tables do not apply: each cell prepared, after the prediction
                          auto squaring               = make_flux_based_scheme<cfg>(SquaringKernel<2, 2>{});
                          prepared.finer_level_flux() = 1;
                          squaring.finer_level_flux() = 1;
                          EXPECT_LT(max_relative_difference(evaluate(prepared, input), evaluate(squaring, input)), relative_tolerance);

                          // an erased kernel prepares too
                          auto erased = erase_flux_kernel(make_flux_based_scheme<cfg>(kernel));
                          n_calls     = 0;
                          EXPECT_EQ(evaluate(erased, input), evaluate(kernel_scheme<Field, 2>(), squared));
                          EXPECT_EQ(n_calls, 2u);
                      });
    }

    // The scheme calls a kernel with its direction known at compile time, on the tables and on the legacy path, and so do the
    // scaled, negated, summed and erased kernels: a kernel keeps its specialisation per direction through the algebra
    TEST(flux_kernel_scheme, direction_known_at_compile_time)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          auto input  = make_field<Field>(mesh, 0.75);

                          std::array<std::size_t, 3> compile_time_calls{};
                          std::size_t run_time_calls = 0;
                          const DirectionKernel<2, 2> kernel{{}, &compile_time_calls, &run_time_calls};
                          auto typed = make_flux_based_scheme<cfg>(kernel);

                          // the number of calls of each overload by the evaluation of a scheme, and its result
                          auto calls_of = [&](auto&& scheme)
                          {
                              compile_time_calls = {};
                              run_time_calls     = 0;
                              const auto values  = evaluate(scheme, input);
                              EXPECT_EQ(run_time_calls, 0u);
                              EXPECT_GT(compile_time_calls[0], 0u);
                              EXPECT_GT(compile_time_calls[1], 0u);
                              return std::make_pair(compile_time_calls, values);
                          };

                          const auto [calls, values] = calls_of(typed);
                          EXPECT_EQ(values, evaluate(kernel_scheme<Field, 2>(), input));
                          EXPECT_EQ(calls_of(2. * typed).first, calls);
                          EXPECT_EQ(calls_of(-typed).first, calls);
                          EXPECT_EQ(calls_of(erase_flux_kernel(typed)).first, calls);
                          const auto twice = calls_of(typed + typed).first;
                          EXPECT_EQ(twice[0], 2 * calls[0]);
                          EXPECT_EQ(twice[1], 2 * calls[1]);

                          // the legacy path
                          auto legacy               = typed;
                          legacy.finer_level_flux() = 1;
                          calls_of(legacy);
                          calls_of(erase_flux_kernel(legacy));
                      });
    }

    // A kernel written for the directions known at compile time only, or with the direction as `auto`, is a kernel
    namespace
    {
        struct CompileTimeOnly
        {
            template <std::size_t d>
            void operator()(flux_direction<d>, const std::array<const double*, 2>& values, double, double* flux) const
            {
                flux[0] = static_cast<double>(d + 1) * values[0][0];
            }
        };
    }

    TEST(flux_kernel_scheme, kernel_of_a_direction_known_at_compile_time)
    {
        auto generic = [](auto d, const std::array<const double*, 2>& values, double, double* flux)
        {
            flux[0] = static_cast<double>(d + 1) * values[0][0];
        };
        static_assert(flux_kernel<CompileTimeOnly, double, 2, 2>);
        static_assert(flux_kernel<decltype(generic), double, 2, 2>);
        static_assert(!flux_kernel<int, double, 2, 2>);

        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = ScalarField<std::decay_t<decltype(mesh)>, double>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          auto u      = make_scalar_field<double>("u", mesh);
                          fill_all(u, 0.9);
                          u.ghosts_updated() = true;
                          auto run_time      = [](std::size_t d, const std::array<const double*, 2>& values, double, double* flux)
                          {
                              flux[0] = static_cast<double>(d + 1) * values[0][0];
                          };
                          const auto expected = evaluate(make_flux_based_scheme<cfg>(run_time), u);
                          EXPECT_EQ(evaluate(make_flux_based_scheme<cfg>(CompileTimeOnly{}), u), expected);
                          EXPECT_EQ(evaluate(make_flux_based_scheme<cfg>(generic), u), expected);
                      });
    }

    // Outside the conditions of the tables, the kernel runs through the std::function of a FluxBasedScheme
    TEST(flux_kernel_scheme, fallback_outside_the_conditions_of_the_tables)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input  = make_field<Field>(mesh, 0.15);

                          auto legacy               = make_test_scheme<Field, 2>();
                          auto typed                = kernel_scheme<Field, 2>();
                          legacy.finer_level_flux() = 1;
                          typed.finer_level_flux()  = 1;
                          EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);

                          // the conversion is available to the user
                          auto converted = kernel_scheme<Field, 2>().to_flux_based_scheme();
                          auto plain     = make_test_scheme<Field, 2>();
                          EXPECT_LT(max_relative_difference(evaluate(converted, input), evaluate(plain, input)), relative_tolerance);
                      });

        // a periodic mesh
        with_adapted_field<2>(true,
                              [&](auto& u)
                              {
                                  auto& mesh  = u.mesh();
                                  using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                                  auto input  = make_field<Field>(mesh, 0.35);
                                  auto legacy = make_test_scheme<Field, 2>();
                                  auto typed  = kernel_scheme<Field, 2>();
                                  EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);
                              });
    }

    // Two schemes with a kernel are added only if they read the same cells
    TEST(flux_kernel_scheme, sum_needs_the_same_stencils)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          auto input  = make_field<Field>(mesh, 0.3);

                          auto first = kernel_scheme<Field, 2>();
                          auto same  = make_flux_based_scheme<cfg>(DifferenceKernel<2, 2>{});
                          EXPECT_NO_THROW(first + same);

                          // the stencil of a direction in another order
                          FluxDefinition<cfg> reversed;
                          static_for<0, 2>::apply(
                              [&](auto _d)
                              {
                                  static constexpr std::size_t d = _d();
                                  reversed[d].stencil            = line_stencil<2, d>(1, 0);
                              });
                          auto other = make_flux_based_scheme<cfg>(DifferenceKernel<2, 2>{}, reversed);
                          try
                          {
                              auto sum = first + other;
                              FAIL() << "the schemes have different stencils";
                          }
                          catch (const std::invalid_argument& error)
                          {
                              EXPECT_NE(std::string(error.what()).find("stencils differ in the direction 0"), std::string::npos)
                                  << error.what();
                          }
                          EXPECT_THROW(other + first, std::invalid_argument);

                          // another direction of the flux
                          FluxDefinition<cfg> turned;
                          turned[1].direction(0) = 1;
                          turned[1].direction(1) = 0;
                          auto turned_scheme     = make_flux_based_scheme<cfg>(DifferenceKernel<2, 2>{}, turned);
                          EXPECT_THROW(first + turned_scheme, std::invalid_argument);

                          // the sum of schemes of the same stencils reads them
                          auto sum = first + same;
                          auto v   = evaluate(sum, input);
                          auto a   = evaluate(first, input);
                          auto b   = evaluate(same, input);
                          for (std::size_t k = 0; k < a.size(); ++k)
                          {
                              a[k] += b[k];
                          }
                          EXPECT_LT(max_relative_difference(v, a), relative_tolerance);
                      });
    }

    // The tables are decided per direction: a periodic direction runs the legacy traversal, the others the tables
    TEST(flux_kernel_scheme, tables_per_direction)
    {
        with_periodic_mesh({true, false},
                           [&](auto& mesh)
                           {
                               using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                               auto input  = make_field<Field>(mesh, 0.45);
                               auto legacy = make_test_scheme<Field, 2>();
                               auto typed  = kernel_scheme<Field, 2>();
                               EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);

                               EXPECT_FALSE(typed.flux_tables_report(0).used);
                               EXPECT_TRUE(typed.flux_tables_report(0).requested);
                               EXPECT_FALSE(typed.flux_tables_report(0).applicable);
                               EXPECT_EQ(typed.flux_tables_report(0).reason, FluxTablesFallback::periodic_direction);
                               EXPECT_TRUE(typed.flux_tables_report(1).used);
                               EXPECT_EQ(typed.flux_tables_report(1).reason, FluxTablesFallback::none);
                           });
    }

    // The fallback is observable and can warn once
    TEST(flux_kernel_scheme, fallback_report_and_warning)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input  = make_field<Field>(mesh, 0.15);

                          auto typed               = kernel_scheme<Field, 2>();
                          typed.finer_level_flux() = 1;
                          typed.warn_on_flux_tables_fallback();
                          testing::internal::CaptureStderr();
                          evaluate(typed, input);
                          evaluate(typed, input);
                          const std::string warning = testing::internal::GetCapturedStderr();
                          for (std::size_t d = 0; d < 2; ++d)
                          {
                              EXPECT_FALSE(typed.flux_tables_report(d).used);
                              EXPECT_EQ(typed.flux_tables_report(d).reason, FluxTablesFallback::finer_level_flux);
                          }
                          // once per direction
                          std::size_t n_warnings = 0;
                          for (auto at = warning.find("runs without flux tables"); at != std::string::npos;
                               at      = warning.find("runs without flux tables", at + 1))
                          {
                              ++n_warnings;
                          }
                          EXPECT_EQ(n_warnings, 2u) << warning;

                          // no warning, and the tables used, without finer levels
                          auto quiet = kernel_scheme<Field, 2>();
                          quiet.warn_on_flux_tables_fallback();
                          testing::internal::CaptureStderr();
                          evaluate(quiet, input);
                          EXPECT_TRUE(testing::internal::GetCapturedStderr().empty());
                          EXPECT_TRUE(quiet.flux_tables_report(0).used);
                      });
    }

    // A scheme with a kernel asks for the tables by default, and runs the legacy traversal with use_flux_tables(false)
    TEST(flux_kernel_scheme, tables_can_be_disabled)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto input  = make_field<Field>(mesh, 0.85);

                          auto typed = kernel_scheme<Field, 2>();
                          EXPECT_TRUE(typed.flux_tables_requested());
                          const auto with_tables = evaluate(typed, input);

                          typed.use_flux_tables(false);
                          EXPECT_FALSE((2. * typed).flux_tables_requested());
                          EXPECT_FALSE(erase_flux_kernel(typed).flux_tables_requested());
                          EXPECT_FALSE(typed.to_flux_based_scheme().flux_tables_requested());
                          EXPECT_LT(max_relative_difference(evaluate(typed, input), with_tables), relative_tolerance);
                          for (std::size_t d = 0; d < 2; ++d)
                          {
                              EXPECT_FALSE(typed.flux_tables_report(d).requested);
                              EXPECT_TRUE(typed.flux_tables_report(d).applicable);
                              EXPECT_FALSE(typed.flux_tables_report(d).used);
                              EXPECT_EQ(typed.flux_tables_report(d).reason, FluxTablesFallback::not_requested);
                          }
                      });
    }

    // The settings are the ones of the other schemes: the getter of enable_max_level_flux, copied by the compositions
    TEST(flux_kernel_scheme, settings_are_shared_with_flux_based_scheme)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto typed  = kernel_scheme<Field, 2>();
                          auto legacy = make_test_scheme<Field, 2>();
                          EXPECT_FALSE(typed.enable_max_level_flux());
                          typed.enable_max_level_flux(true);
                          legacy.enable_max_level_flux(true);
                          EXPECT_TRUE(typed.enable_max_level_flux());
                          EXPECT_EQ(typed.finer_level_flux(), legacy.finer_level_flux());
                          EXPECT_TRUE(typed.enable_finer_level_flux());
                          typed.include_boundary_fluxes(false);
                          auto scaled = 2. * typed;
                          EXPECT_FALSE(scaled.include_boundary_fluxes());
                          EXPECT_TRUE(scaled.enable_max_level_flux());
                          auto erased = erase_flux_kernel(typed);
                          EXPECT_FALSE(erased.include_boundary_fluxes());
                          EXPECT_TRUE(erased.enable_max_level_flux());
                      });
    }

    namespace
    {
        // The std::function scheme of the flux of the squared values plus one, as SquaringKernel and PreparedKernel compute it
        template <class Field, std::size_t S>
        auto make_squared_function_scheme()
        {
            using cfg                = FluxConfig<SchemeType::NonLinear, S, Field, Field>;
            constexpr std::size_t nc = Field::n_comp;

            FluxDefinition<cfg> flux;
            static_for<0, Field::dim>::apply(
                [&](auto integral_constant_d)
                {
                    static constexpr std::size_t d = decltype(integral_constant_d)::value;
                    flux[d].cons_flux_function     = [](FluxValue<cfg>& f, const StencilData<cfg>& data, const StencilValues<cfg>& values)
                    {
                        std::array<std::array<double, nc>, S> u;
                        for (std::size_t s = 0; s < S; ++s)
                        {
                            for (std::size_t c = 0; c < nc; ++c)
                            {
                                u[s][c] = values[s][c] * values[s][c] + 1.;
                            }
                        }
                        std::array<double, nc> result;
                        test_flux<S, nc>(d, u, data.cell_length, result);
                        for (std::size_t c = 0; c < nc; ++c)
                        {
                            f[c] = result[c];
                        }
                    };
                });
            return make_flux_based_scheme(flux);
        }

        // The typed kernels on the legacy path with the fluxes at max_level (finer_level_flux() = -1), against the std::function
        // schemes of the same fluxes, on a mesh with several level gaps
        template <std::size_t S, class Mesh>
        void expect_max_level_flux_same_as_function(Mesh& mesh, double seed)
        {
            using Field = VectorField<Mesh, double, 2>;
            using cfg   = FluxConfig<SchemeType::NonLinear, S, Field, Field>;

            const auto& cells = mesh[Mesh::mesh_id_t::cells];
            // Several level gaps (a subdomain only holds part of the levels with MPI)
#ifndef SAMURAI_WITH_MPI
            EXPECT_GE(cells.max_level() - cells.min_level(), 2u);
#else
            EXPECT_GE(cells.max_level(), cells.min_level());
#endif
            auto input = make_field<Field>(mesh, seed);

            auto legacy               = make_test_scheme<Field, S>();
            auto typed                = kernel_scheme<Field, S>();
            legacy.finer_level_flux() = -1;
            typed.finer_level_flux()  = -1;
            EXPECT_LT(max_relative_difference(evaluate(typed, input), evaluate(legacy, input)), relative_tolerance);
            for (std::size_t d = 0; d < 2; ++d)
            {
                EXPECT_FALSE(typed.flux_tables_report(d).used);
                EXPECT_EQ(typed.flux_tables_report(d).reason, FluxTablesFallback::finer_level_flux);
            }

            // a kernel that prepares its values: each stencil cell prepared after the prediction
            std::size_t n_calls = 0;
            std::size_t n_cells = 0;
            PreparedKernel<S, 2> kernel{{}, &n_calls, &n_cells};
            auto prepared                     = make_flux_based_scheme<cfg>(kernel);
            auto squared_legacy               = make_squared_function_scheme<Field, S>();
            prepared.finer_level_flux()       = -1;
            squared_legacy.finer_level_flux() = -1;
            EXPECT_LT(max_relative_difference(evaluate(prepared, input), evaluate(squared_legacy, input)), relative_tolerance);

            // enable_max_level_flux(true) is the same setting
            auto enabled = kernel_scheme<Field, S>();
            enabled.enable_max_level_flux(true);
            EXPECT_EQ(enabled.finer_level_flux(), -1);
            EXPECT_LT(max_relative_difference(evaluate(enabled, input), evaluate(legacy, input)), relative_tolerance);
        }
    }

    TEST(flux_kernel_scheme, max_level_flux_stencil_of_two_cells)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          expect_max_level_flux_same_as_function<2>(mesh, 0.35);
                      });
#ifndef SAMURAI_WITH_MPI // DomainBuilder is not implemented with MPI
        with_hole_mesh(1,
                       [&](auto& mesh)
                       {
                           expect_max_level_flux_same_as_function<2>(mesh, 0.45);
                       });
#endif
    }

    TEST(flux_kernel_scheme, max_level_flux_stencil_of_four_cells)
    {
        with_box_mesh(2,
                      [&](auto& mesh)
                      {
                          expect_max_level_flux_same_as_function<4>(mesh, 0.65);
                      });
    }

    // The fallback follows the geometry that the user changes between two applications of the same explicit application
    TEST(flux_kernel_scheme, fallback_follows_the_geometry_changed_after_a_first_application)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
                          auto input  = make_field<Field>(mesh, 0.6);

                          auto apply = [&](auto& explicit_scheme)
                          {
                              auto u = input;
                              auto v = explicit_scheme.apply_to(u);
                              return std::vector<double>(v.data(), v.data() + v.array().size());
                          };

                          auto typed               = kernel_scheme<Field, 2>();
                          typed.finer_level_flux() = 1; // the legacy traversal
                          auto explicit_scheme     = make_explicit(typed);
                          const auto first         = apply(explicit_scheme);

                          // the same scheme on the stencils read in the other order
                          FluxDefinition<cfg> reversed;
                          static_for<0, 2>::apply(
                              [&](auto _d)
                              {
                                  static constexpr std::size_t d     = _d();
                                  typed.flux_definition()[d].stencil = line_stencil<2, d>(1, 0);
                                  reversed[d].stencil                = line_stencil<2, d>(1, 0);
                              });
                          auto fresh               = make_flux_based_scheme<cfg>(TestKernel<2, 2>{}, reversed);
                          fresh.finer_level_flux() = 1;
                          const auto second        = apply(explicit_scheme);
                          EXPECT_NE(first, second);
                          expect_same_as_legacy(second, evaluate(fresh, input));

                          // and the settings changed in between
                          typed.include_boundary_fluxes(false);
                          fresh.include_boundary_fluxes(false);
                          expect_same_as_legacy(apply(explicit_scheme), evaluate(fresh, input));
                      });
    }

    // The conversion to a FluxBasedScheme and the legacy adapter take every setting of the scheme
    TEST(flux_kernel_scheme, settings_are_copied_to_the_flux_based_scheme)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          auto typed  = kernel_scheme<Field, 2>();
                          typed.set_name("typed");
                          typed.finer_level_flux() = 1;
                          typed.include_boundary_fluxes(false);
                          typed.warn_on_flux_tables_fallback();
                          const auto converted = typed.to_flux_based_scheme();
                          EXPECT_EQ(converted.name(), "typed");
                          EXPECT_EQ(converted.finer_level_flux(), 1);
                          EXPECT_FALSE(converted.include_boundary_fluxes());
                          EXPECT_TRUE(converted.warns_on_flux_tables_fallback());
                      });
    }

    // The sum has one include_boundary_fluxes() and one finer_level_flux(): schemes that differ in them are rejected
    TEST(flux_kernel_scheme, sum_needs_the_same_evaluation_settings)
    {
        with_box_mesh(1,
                      [&](auto& mesh)
                      {
                          using Field = VectorField<std::decay_t<decltype(mesh)>, double, 2>;
                          using cfg   = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;

                          auto first = kernel_scheme<Field, 2>();
                          auto other = make_flux_based_scheme<cfg>(DifferenceKernel<2, 2>{});
                          EXPECT_NO_THROW(first + other);

                          first.include_boundary_fluxes(false);
                          EXPECT_THROW(first + other, std::invalid_argument);
                          EXPECT_THROW(other + first, std::invalid_argument);
                          other.include_boundary_fluxes(false);
                          EXPECT_NO_THROW(first + other);

                          first.finer_level_flux() = 1;
                          EXPECT_THROW(first + other, std::invalid_argument);
                          EXPECT_THROW(other + first, std::invalid_argument);
                          other.finer_level_flux() = 1;
                          EXPECT_NO_THROW(first + other);
                      });
    }
}
