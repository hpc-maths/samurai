// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The fluxes at finer levels (finer_level_flux() != 0) of a non-linear flux-based scheme, from the flux tables and from
// the legacy traversal of the interfaces:
//
//   - benchmark_finer_flux_table_memory: the size of the tables of a 3D mesh, for a stencil of 6 cells and the prediction
//     stencil radii 0 to 2, and the time to record them. Counters: rows, pool indices, bytes.
//   - benchmark_finer_flux_apply: one evaluation of a scheme on a 2D adapted mesh, with a flux kernel or a std::function
//     flux, from the tables or the traversal, at finer_level_flux() 0, 1 and -1.
//   - benchmark_finer_flux_level_0_rows: one evaluation on a uniform mesh, where every interface has its flux at its own
//     level: the rows of the tables with fluxes at finer levels (finer_level_flux() -1) against the plain rows (0).
//
// The ghosts of the input are filled once, before the timed loop: only the evaluation of the fluxes is measured.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>

#include <benchmark/benchmark.h>

#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

namespace
{
    // A Burgers flux on 6 cells: the centred flux of the two cells of the interface, a Rusanov dissipation, and a
    // correction from the outer cells, so that every stencil cell is read.
    struct BurgersKernel6
    {
        void operator()(std::size_t, const std::array<const double*, 6>& u, double, double* flux) const
        {
            const double l     = *u[2];
            const double r     = *u[3];
            const double speed = std::max(std::abs(l), std::abs(r));
            flux[0]            = 0.25 * (l * l + r * r) - 0.5 * speed * (r - l) + 0.01 * ((*u[0] - *u[5]) + 2. * (*u[4] - *u[1]));
        }
    };

    // The same on 2 cells
    struct BurgersKernel2
    {
        void operator()(std::size_t, const std::array<const double*, 2>& u, double, double* flux) const
        {
            const double l     = *u[0];
            const double r     = *u[1];
            const double speed = std::max(std::abs(l), std::abs(r));
            flux[0]            = 0.25 * (l * l + r * r) - 0.5 * speed * (r - l);
        }
    };

    template <std::size_t S>
    using burgers_kernel_t = std::conditional_t<S == 2, BurgersKernel2, BurgersKernel6>;

    template <std::size_t dim, std::size_t prediction_radius>
    auto make_config(std::size_t min_level, std::size_t max_level, int stencil_radius)
    {
        return samurai::mesh_config<dim, static_cast<int>(prediction_radius)>()
            .min_level(min_level)
            .max_level(max_level)
            .max_stencil_radius(stencil_radius)
            .disable_args_parse();
    }

    // A mesh of the unit hypercube adapted around a sphere, with level jumps in every direction. The adaptation runs
    // with a prediction stencil radius of 1, the mesh has the cells it gives and the radius `prediction_radius`.
    template <std::size_t dim, std::size_t prediction_radius>
    auto make_adapted_mesh(std::size_t min_level, std::size_t max_level, int stencil_radius)
    {
        xt::xtensor_fixed<double, xt::xshape<dim>> min_corner;
        xt::xtensor_fixed<double, xt::xshape<dim>> max_corner;
        min_corner.fill(0.);
        max_corner.fill(1.);
        auto mesh = samurai::mra::make_mesh(samurai::Box<double, dim>(min_corner, max_corner),
                                            make_config<dim, 1>(min_level, max_level, stencil_radius));
        auto u    = samurai::make_scalar_field<double>("u", mesh);
        samurai::for_each_cell(mesh,
                               [&](const auto& cell)
                               {
                                   double r2 = 0;
                                   for (std::size_t k = 0; k < dim; ++k)
                                   {
                                       r2 += (cell.center(k) - 0.45) * (cell.center(k) - 0.45);
                                   }
                                   u[cell] = std::tanh(40 * (std::sqrt(r2) - 0.25));
                               });
        samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
        samurai::make_MRAdapt(u)(samurai::mra_config().epsilon(1e-3));
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        return samurai::mra::make_mesh(u.mesh()[mesh_id_t::cells], make_config<dim, prediction_radius>(min_level, max_level, stencil_radius));
    }

    // The input of a scheme on S cells, its ghosts filled
    template <std::size_t S, class Mesh>
    auto make_input(Mesh& mesh)
    {
        auto u = samurai::make_scalar_field<double>("u", mesh);
        samurai::for_each_cell(mesh,
                               [&](const auto& cell)
                               {
                                   u[cell] = std::sin(7. * cell.center(0)) + 0.5 * std::cos(5. * cell.center(1));
                               });
        samurai::make_bc<samurai::Dirichlet<S / 2>>(u, 0.);
        samurai::update_ghost_mr(u);
        return u;
    }

    template <class Mesh>
    double cells_of(const Mesh& mesh)
    {
        return static_cast<double>(mesh.nb_cells(Mesh::mesh_id_t::cells));
    }

    // The scheme of the benchmark kernel on S cells, as a flux kernel and as a std::function flux
    template <std::size_t S, class Field>
    auto make_schemes(bool tables, int finer_level_flux)
    {
        using cfg   = samurai::FluxConfig<samurai::SchemeType::NonLinear, S, Field, Field>;
        auto kernel = samurai::make_flux_based_scheme<cfg>(burgers_kernel_t<S>{});
        auto scheme = kernel.to_flux_based_scheme();
        kernel.use_flux_tables(tables);
        kernel.finer_level_flux() = finer_level_flux;
        scheme.use_flux_tables(tables);
        scheme.finer_level_flux() = finer_level_flux;
        return std::make_pair(kernel, scheme);
    }

    template <class Scheme, class Field>
    void run_evaluations(benchmark::State& state, Scheme& scheme, Field& u)
    {
        auto v = scheme(u); // records the tables
        for (auto _ : state)
        {
            v = scheme(u);
            benchmark::DoNotOptimize(v.array().data());
            benchmark::ClobberMemory();
        }
        state.counters["cells"] = cells_of(u.mesh());
    }
}

// The tables of the three directions of a 3D mesh, for a stencil of 6 cells and finer_level_flux() -1. Template: the
// prediction stencil radius.
template <std::size_t radius>
void benchmark_finer_flux_table_memory(benchmark::State& state)
{
    constexpr std::size_t dim = 3;
    constexpr std::size_t S   = 6;
    // The box of a prediction of radius r reaches 1 + 2r cells along the direction and 2r across
    auto mesh   = make_adapted_mesh<dim, radius>(2, 6, static_cast<int>(std::max<std::size_t>(3, 1 + 2 * radius)));
    using Field = samurai::ScalarField<decltype(mesh), double>;
    using cfg   = samurai::FluxConfig<samurai::SchemeType::NonLinear, S, Field, Field>;
    const samurai::FluxDefinition<cfg> definition;

    double rows  = 0;
    double pool  = 0;
    double bytes = 0;
    for (auto _ : state)
    {
        rows  = 0;
        pool  = 0;
        bytes = 0;
        for (std::size_t d = 0; d < dim; ++d)
        {
            const auto key   = samurai::detail::make_finer_flux_rows_key<radius>(d, definition[d].stencil, true, -1);
            const auto table = samurai::detail::record_entries(mesh, key);
            using entry_t    = typename decltype(key)::entry_type;
            rows += static_cast<double>(table.entries.size());
            pool += static_cast<double>(table.pool.size());
            bytes += static_cast<double>(table.entries.size() * sizeof(entry_t) + table.pool.size() * sizeof(std::size_t));
            benchmark::DoNotOptimize(table.entries.data());
        }
    }
    state.counters["cells"]         = cells_of(mesh);
    state.counters["rows"]          = rows;
    state.counters["pool_indices"]  = pool;
    state.counters["bytes"]         = bytes;
    state.counters["bytes_per_row"] = bytes / rows;
}

BENCHMARK(benchmark_finer_flux_table_memory<0>)->Unit(benchmark::kMillisecond);
BENCHMARK(benchmark_finer_flux_table_memory<1>)->Unit(benchmark::kMillisecond);
BENCHMARK(benchmark_finer_flux_table_memory<2>)->Unit(benchmark::kMillisecond);

// One evaluation on a 2D adapted mesh, levels 3 to 10. Args: finer_level_flux(), the flux (0 kernel, 1 std::function),
// the path (0 traversal, 1 tables).
template <std::size_t S>
void benchmark_finer_flux_apply(benchmark::State& state)
{
    const int finer_level_flux = static_cast<int>(state.range(0));
    const bool function        = state.range(1) != 0;
    const bool tables          = state.range(2) != 0;

    auto mesh             = make_adapted_mesh<2, 1>(3, 10, 3);
    auto u                = make_input<S>(mesh);
    auto [kernel, scheme] = make_schemes<S, decltype(u)>(tables, finer_level_flux);
    if (function)
    {
        run_evaluations(state, scheme, u);
    }
    else
    {
        run_evaluations(state, kernel, u);
    }
    state.SetLabel(std::string(function ? "function" : "kernel") + (tables ? ", tables" : ", traversal"));
}

BENCHMARK(benchmark_finer_flux_apply<2>)
    ->Unit(benchmark::kMillisecond)
    ->ArgsProduct({
        {0, 1, -1},
        {0, 1},
        {0, 1}
})
    ->ArgNames({"flf", "function", "tables"});
BENCHMARK(benchmark_finer_flux_apply<6>)
    ->Unit(benchmark::kMillisecond)
    ->ArgsProduct({
        {0, 1, -1},
        {0, 1},
        {0, 1}
})
    ->ArgNames({"flf", "function", "tables"});

// One evaluation with the tables on a uniform 2D mesh of level 10: every row has its flux at its own level. Arg:
// finer_level_flux(), 0 (the plain rows) or -1 (the rows of the tables with fluxes at finer levels, delta_l = 0).
template <std::size_t S>
void benchmark_finer_flux_level_0_rows(benchmark::State& state)
{
    auto mesh             = make_adapted_mesh<2, 1>(10, 10, 3);
    auto u                = make_input<S>(mesh);
    auto [kernel, scheme] = make_schemes<S, decltype(u)>(true, static_cast<int>(state.range(0)));
    run_evaluations(state, kernel, u);
}

BENCHMARK(benchmark_finer_flux_level_0_rows<2>)->Unit(benchmark::kMillisecond)->Arg(0)->Arg(-1)->ArgName("flf");
BENCHMARK(benchmark_finer_flux_level_0_rows<6>)->Unit(benchmark::kMillisecond)->Arg(0)->Arg(-1)->ArgName("flf");

BENCHMARK_MAIN();
