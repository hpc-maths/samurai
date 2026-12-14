// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// What the tests of the flux tables and of the flux kernels share: a nonlinear flux as a function and as a kernel, the
// meshes with level jumps they run on, the fields they apply the schemes to, and the comparisons of their results.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#include "entry_table_test_utils.hpp"

namespace samurai::test
{
    // A conservative flux, nonlinear in the values of the stencil and coupling the components, that depends on
    // the direction and on the length of the cells.
    template <std::size_t S, std::size_t n_comp>
    void test_flux(std::size_t d, const std::array<std::array<double, n_comp>, S>& u, double h, std::array<double, n_comp>& flux)
    {
        constexpr std::size_t left  = S / 2 - 1;
        constexpr std::size_t right = S / 2;
        for (std::size_t c = 0; c < n_comp; ++c)
        {
            const double l = u[left][c];
            const double r = u[right][c];
            flux[c] = (1. + 0.3 * static_cast<double>(d)) * 0.5 * (l * l + r * r) + 0.1 * l * u[right][(c + 1) % n_comp] - 0.02 * h * (r - l);
            if constexpr (S == 4)
            {
                flux[c] += 0.05 * (u[0][c] - u[3][c]);
            }
        }
    }

    // test_flux as a flux kernel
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

    template <class Field, std::size_t S>
    auto make_test_scheme()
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
                            u[s][c] = values[s][c];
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

    // 2D mesh of the unit square adapted around a blob at the corner, so that every level has jumps in all directions. Its
    // max stencil radius is `radius`, its prediction stencil radius `prediction_radius`.
    template <int prediction_radius = default_config::prediction_stencil_radius, class Func>
    void with_box_mesh(std::size_t radius, Func&& f)
    {
        constexpr std::size_t dim = 2;
        auto config               = mesh_config<dim, prediction_radius>()
                          .min_level(2)
                          .max_level(6)
                          .max_stencil_radius(static_cast<int>(radius))
                          .disable_args_parse();
        auto mesh = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        auto u    = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          const double x = cell.center(0) - 0.1;
                          const double y = cell.center(1) - 0.3;
                          u[cell]        = std::exp(-100 * (x * x + y * y)) + std::tanh(40 * (cell.center(0) - 0.7))
                                  + 0.3 * std::tanh(60 * (cell.center(0) * cell.center(1) - 0.35));
                      });
        make_bc<Dirichlet<1>>(u, 0.);
        make_MRAdapt(u)(mra_config().epsilon(1e-3));
        f(u.mesh());
    }

    // A square with a square hole: a domain that is not a rectangle
    template <class Func>
    void with_hole_mesh(std::size_t radius, Func&& f)
    {
        constexpr std::size_t dim = 2;
        DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        domain.remove({0.25, 0.25}, {0.75, 0.75});
        auto config = mesh_config<dim>()
                          .min_level(4)
                          .max_level(6)
                          .max_stencil_radius(static_cast<int>(radius))
                          .scaling_factor(1.)
                          .disable_args_parse();
        auto mesh = mra::make_mesh(domain, config);
        auto u    = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = std::tanh(100 * (cell.center(0) - 0.85));
                      });
        make_bc<Neumann<1>>(u, 0.);
        make_MRAdapt(u)(mra_config().epsilon(1e-3));
        f(u.mesh());
    }

    // 2D mesh of the unit square adapted around a blob, periodic in the directions given, with level jumps
    template <class Func>
    void with_periodic_mesh(const std::array<bool, 2>& periodic, Func&& f)
    {
        constexpr std::size_t dim = 2;
        auto config = mesh_config<dim>().min_level(2).max_level(6).max_stencil_radius(1).periodic(periodic).disable_args_parse();
        auto mesh   = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        auto u      = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          const double x = cell.center(0) - 0.4;
                          const double y = cell.center(1) - 0.6;
                          u[cell]        = std::tanh(40 * (std::sqrt(x * x + y * y) - 0.2));
                      });
        make_bc<Neumann<1>>(u, 0.);
        make_MRAdapt(u)(mra_config().epsilon(1e-3));
        f(u.mesh());
    }

    // Mesh of the unit cube of dimension dim, periodic in the directions given, with the levels [min_level, max_level] and a
    // stencil radius `radius`. When the levels differ, it is adapted around a ball near the corner 0, whose distance is measured
    // through the periodic boundaries: the ball crosses them, and the cells on both sides of a periodic boundary are of
    // different levels in places (see has_level_jump_across_boundary()).
    template <std::size_t dim, class Func>
    void
    with_periodic_ball_mesh(const std::array<bool, dim>& periodic, std::size_t min_level, std::size_t max_level, std::size_t radius, Func&& f)
    {
        auto config = mesh_config<dim>()
                          .min_level(min_level)
                          .max_level(max_level)
                          .max_stencil_radius(static_cast<int>(radius))
                          .periodic(periodic)
                          .disable_args_parse();
        auto mesh = mra::make_mesh(Box<double, dim>(xt::zeros<double>({dim}), xt::ones<double>({dim})), config);
        auto u    = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          double r2 = 0;
                          for (std::size_t k = 0; k < dim; ++k)
                          {
                              double x = std::abs(cell.center(k) - 0.07 - 0.03 * static_cast<double>(k));
                              if (periodic[k])
                              {
                                  x = std::min(x, 1. - x);
                              }
                              r2 += x * x;
                          }
                          u[cell] = std::tanh(40 * (std::sqrt(r2) - 0.3));
                      });
        make_bc<Neumann<1>>(u, 0.);
        if (max_level > min_level)
        {
            make_MRAdapt(u)(mra_config().epsilon(1e-3));
        }
        f(u.mesh());
    }

    // Whether a cell at the boundary 0 of the direction d and a cell at its boundary 1 face each other through the periodic
    // boundary while being of different levels: a level jump across the periodic boundary
    template <class Mesh>
    bool has_level_jump_across_boundary(const Mesh& mesh, std::size_t d)
    {
        constexpr std::size_t dim = Mesh::dim;

        struct Face
        {
            std::size_t level;
            std::array<double, dim> lower;
            double length;
        };

        std::vector<Face> low;
        std::vector<Face> high;
        constexpr double eps = 1e-12;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          Face face{cell.level, {}, cell.length};
                          for (std::size_t k = 0; k < dim; ++k)
                          {
                              face.lower[k] = cell.corner(k);
                          }
                          if (std::abs(cell.corner(d)) < eps)
                          {
                              low.push_back(face);
                          }
                          if (std::abs(cell.corner(d) + cell.length - 1.) < eps)
                          {
                              high.push_back(face);
                          }
                      });
        for (const auto& a : low)
        {
            for (const auto& b : high)
            {
                bool facing = a.level != b.level;
                for (std::size_t k = 0; k < dim && facing; ++k)
                {
                    facing = k == d || (a.lower[k] < b.lower[k] + b.length - eps && b.lower[k] < a.lower[k] + a.length - eps);
                }
                if (facing)
                {
                    return true;
                }
            }
        }
        return false;
    }

    template <std::size_t dim, class Func>
    void with_3d_mesh(Func&& f)
    {
        auto config = mesh_config<dim>().min_level(2).max_level(4).max_stencil_radius(1).disable_args_parse();
        auto mesh   = mra::make_mesh(Box<double, dim>(xt::zeros<double>({dim}), xt::ones<double>({dim})), config);
        auto u      = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          double r2 = 0;
                          for (std::size_t k = 0; k < dim; ++k)
                          {
                              r2 += (cell.center(k) - 0.3) * (cell.center(k) - 0.3);
                          }
                          u[cell] = std::tanh(30 * (std::sqrt(r2) - 0.2));
                      });
        make_bc<Dirichlet<1>>(u, 0.);
        make_MRAdapt(u)(mra_config().epsilon(1e-2));
        f(u.mesh());
    }

    // An input field of a scheme with different values in every cell and ghost, and its ghosts "up to date" so that
    // the scheme reads them as they are
    template <class Field, class Mesh>
    Field make_input(Mesh& mesh, double seed)
    {
        auto u = make_vector_field<double, Field::n_comp>("u", mesh);
        fill_all(u, seed);
        u.ghosts_updated() = true;
        return u;
    }

    template <class Field>
    std::vector<double> evaluate(auto&& scheme, const Field& input)
    {
        auto u = input;
        auto v = scheme(u);
        return std::vector<double>(v.data(), v.data() + v.array().size());
    }

    // The values of a scheme evaluated from the flux tables against the same scheme evaluated by the legacy
    // application. Both add the fluxes of a cell in the same order, so the values are equal bit for bit, except
    // with OpenMP: the legacy application then adds the contributions of the interfaces with atomic updates,
    // in an order of its own (a difference of a few ulps), while the tables keep one order.
    inline void expect_same_as_legacy(const std::vector<double>& values, const std::vector<double>& legacy)
    {
#ifdef SAMURAI_WITH_OPENMP
        ASSERT_EQ(values.size(), legacy.size());
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            EXPECT_NEAR(values[i], legacy[i], 1e-11 * (1. + std::abs(legacy[i]))) << "at " << i;
        }
#else
        EXPECT_EQ(values, legacy);
#endif
    }

    inline double max_relative_difference(const std::vector<double>& a, const std::vector<double>& b)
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

    // The values of a scheme with a flux kernel against those of the std::function scheme of the same flux: the kernel is
    // inlined in the loop over the interfaces, where the compiler may contract a multiplication and an addition into a fused
    // multiply-add and order the evaluation of the formula otherwise, so the values agree to round-off only.
    inline void expect_same_up_to_round_off(const std::vector<double>& values, const std::vector<double>& reference)
    {
        EXPECT_LT(max_relative_difference(values, reference), 1e-11);
    }

    // The values of two schemes added, as the sum of two schemes should give them
    inline std::vector<double> sum_of(std::vector<double> a, const std::vector<double>& b)
    {
        EXPECT_EQ(a.size(), b.size());
        for (std::size_t k = 0; k < a.size() && k < b.size(); ++k)
        {
            a[k] += b[k];
        }
        return a;
    }

    // The number of warnings of a fallback of the flux tables in what a scheme printed on the standard error
    inline std::size_t count_fallback_warnings(const std::string& text)
    {
        const std::string warning = "runs without flux tables";
        std::size_t count         = 0;
        for (auto at = text.find(warning); at != std::string::npos; at = text.find(warning, at + 1))
        {
            ++count;
        }
        return count;
    }

    // Checks that the last application of `scheme` ran without the flux tables in every direction, for `reason`
    template <class Scheme>
    void expect_fallback_in_every_direction(const Scheme& scheme, FluxTablesFallback reason)
    {
        for (std::size_t d = 0; d < Scheme::dim; ++d)
        {
            EXPECT_FALSE(scheme.flux_tables_report(d).used) << "direction " << d;
            EXPECT_EQ(scheme.flux_tables_report(d).reason, reason) << "direction " << d;
        }
    }

    // The settings of the fluxes at finer levels the tests run: at max_level, one and two levels finer.
    inline constexpr std::array<int, 3> finer_level_settings{-1, 1, 2};

    // Checks that the last application of `scheme` ran with the flux tables in every direction
    template <class Scheme>
    void expect_tables_used(const Scheme& scheme)
    {
        for (std::size_t d = 0; d < Scheme::dim; ++d)
        {
            EXPECT_TRUE(scheme.flux_tables_report(d).used) << "direction " << d;
            EXPECT_EQ(scheme.flux_tables_report(d).reason, FluxTablesFallback::none) << "direction " << d;
        }
    }

    // The result with the tables against the legacy traversal, for a std::function flux and for a flux kernel, and with
    // the tables recorded from the set expressions
    template <std::size_t S, class Field, class Mesh>
    void expect_tables_same_as_legacy(Mesh& mesh, int finer_level_flux, bool include_boundary)
    {
        using cfg  = FluxConfig<SchemeType::NonLinear, S, Field, Field>;
        auto input = make_input<Field>(mesh, 0.31);

        auto legacy = make_test_scheme<Field, S>();
        legacy.include_boundary_fluxes(include_boundary);
        legacy.finer_level_flux() = finer_level_flux;
        const auto expected       = evaluate(legacy, input);

#ifndef SAMURAI_WITH_MPI // a subdomain may hold the finest level only
        // the fluxes at finer levels change the result
        auto plain = make_test_scheme<Field, S>();
        plain.include_boundary_fluxes(include_boundary);
        EXPECT_GT(max_relative_difference(evaluate(plain, input), expected), 1e-10);
#endif

        auto tables = make_test_scheme<Field, S>();
        tables.include_boundary_fluxes(include_boundary);
        tables.finer_level_flux() = finer_level_flux;
        tables.use_flux_tables();
        expect_same_as_legacy(evaluate(tables, input), expected);
        expect_tables_used(tables);
        {
            const WithEntryTables without(false);
            expect_same_as_legacy(evaluate(tables, input), expected);
        }

        auto kernel = make_flux_based_scheme<cfg>(TestKernel<S, Field::n_comp>{});
        kernel.include_boundary_fluxes(include_boundary);
        kernel.finer_level_flux() = finer_level_flux;
        const auto from_tables    = evaluate(kernel, input);
        expect_tables_used(kernel);
        kernel.use_flux_tables(false);
        expect_same_up_to_round_off(from_tables, evaluate(kernel, input));
        expect_same_up_to_round_off(from_tables, expected);
    }

    // Checks the rows of the table of the direction d with fluxes at finer levels on `mesh`, for the prediction stencil radius
    // `radius`: a row of delta_l = 0 reads its stencil and has no box row; a row of delta_l > 0 has exactly
    // `expected_box_rows(delta_l)` box rows in the pool, the first cells of the rows of its box, and the ranges of the rows
    // follow one another in the pool, which holds nothing else.
    template <std::size_t radius, class Mesh, std::size_t S, std::size_t dim, class Expected>
    void expect_exact_box_rows(const Mesh& mesh,
                               const StencilAnalyzer<S, dim>& stencil,
                               std::size_t d,
                               int finer_level_flux,
                               Expected&& expected_box_rows)
    {
        const auto key       = detail::make_finer_flux_rows_key<radius>(d, stencil, true, finer_level_flux);
        const auto table     = detail::record_entries(mesh, key);
        const auto n_cells   = mesh.nb_cells(); // the stored cells, ghosts included
        std::size_t next     = 0;
        std::size_t n_finer  = 0;
        std::size_t n_coarse = 0;
        for (const auto& [row, box_rows, delta_l] : table.entries)
        {
            if (delta_l == 0)
            {
                ++n_coarse;
                EXPECT_EQ(box_rows.count, 0);
                for (const auto index : row.stencil)
                {
                    EXPECT_LT(index, n_cells);
                }
                continue;
            }
            ++n_finer;
            const detail::FinerLevelBox<dim, S, radius> box(d, delta_l);
            EXPECT_EQ(box.box_rows(), expected_box_rows(delta_l)) << "delta_l " << delta_l;
            EXPECT_EQ(box_rows.count, expected_box_rows(delta_l)) << "delta_l " << delta_l;
            EXPECT_EQ(box_rows.first, next);
            next += box_rows.count;
            for (const auto index : cells_of(table.pool, box_rows))
            {
                EXPECT_LT(index + box.box_shape()[0] - 1, n_cells);
            }
            for (const auto index : row.stencil)
            {
                EXPECT_EQ(index, detail::no_flux_cell); // unused
            }
        }
        EXPECT_EQ(table.pool.size(), next);
        EXPECT_GT(n_coarse, 0);
#ifndef SAMURAI_WITH_MPI // a subdomain may hold the finest level only
        EXPECT_GT(n_finer, 0);
#endif
    }

    template <std::size_t S, class Mesh>
    void expect_tables_same_as_legacy_for_every_setting(Mesh& mesh)
    {
        using Mesh_t = std::decay_t<Mesh>;
        for (const int finer_level_flux : finer_level_settings)
        {
            SCOPED_TRACE(testing::Message() << "finer_level_flux " << finer_level_flux);
            expect_tables_same_as_legacy<S, VectorField<Mesh_t, double, 2>>(mesh, finer_level_flux, true);
            expect_tables_same_as_legacy<S, VectorField<Mesh_t, double, 2>>(mesh, finer_level_flux, false);
            expect_tables_same_as_legacy<S, VectorField<Mesh_t, double, 1>>(mesh, finer_level_flux, true);
        }
    }
}
