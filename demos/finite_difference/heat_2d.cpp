// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Heat equation in 2D with the centred finite-difference Laplacian and
// explicit Euler on an adaptive point-centred mesh, adapted by
// multiresolution on point values.
//
// The solution is the heat kernel centred off the middle of the unit square;
// every boundary point carries the exact solution (time-dependent Dirichlet
// data). With --reference, the same scheme also runs on the uniform finest
// grid and the program prints the distance between the two solutions.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <fmt/format.h>

#include <samurai/arguments.hpp>
#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/samurai.hpp>
#include <samurai/schemes/fd/diffusion.hpp>
#include <samurai/schemes/fd/point_adapt.hpp>
#include <samurai/schemes/fd/point_io.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>
#include <samurai/schemes/fd/point_mr.hpp>

namespace fs = std::filesystem;

constexpr std::size_t dim = 2;
using Mesh                = samurai::fd::PointMesh<samurai::fd::PointMeshConfig<dim, 4, 1>>;
using coords_t            = xt::xtensor_fixed<double, xt::xshape<dim>>;

struct Parameters
{
    double nu             = 0.01;
    double t0             = 0.0625; // initial width sqrt(4 nu t0) = 0.05
    double Tf             = 0.1;
    double cfl            = 0.5; // dt = cfl * h^2 / (2 dim nu)
    std::string stencil   = "max";
    bool reference        = false;
    std::size_t min_level = 4;
    std::size_t max_level = 8;
    double epsilon        = 1e-3;
    int safety_radius     = 1;
    double refine_factor  = 2;
    fs::path path         = fs::current_path();
    std::string filename  = "FD_heat_2d";
    std::size_t nfiles    = 1;
};

double heat_kernel(const Parameters& params, const coords_t& x, double t)
{
    const double r2 = (x[0] - 0.4) * (x[0] - 0.4) + (x[1] - 0.6) * (x[1] - 0.6);
    const double s  = t + params.t0;
    return params.t0 / s * std::exp(-r2 / (4. * params.nu * s));
}

struct RunResult
{
    std::vector<double> finest_values; // reconstruction on the finest level
    std::size_t n_steps = 0;
};

RunResult run(const Parameters& params, bool adaptive, bool verbose)
{
    const samurai::Box<double, dim> box({0., 0.}, {1., 1.});
    const std::size_t min_level = adaptive ? params.min_level : params.max_level;
    Mesh mesh(box, min_level, params.max_level);
    auto u    = samurai::make_scalar_field<double>("u", mesh);
    auto unp1 = samurai::make_scalar_field<double>("unp1", mesh);

    const auto stencil_level = params.stencil == "point" ? samurai::fd::StencilLevel::point_level : samurai::fd::StencilLevel::max_level;
    const samurai::fd::PointAdaptParameters adapt_parameters{params.epsilon, params.safety_radius, params.refine_factor};
    const auto exact = [&](double t)
    {
        return [&params, t](const auto& x)
        {
            return heat_kernel(params, x, t);
        };
    };

    samurai::for_each_cell(mesh[Mesh::mesh_id_t::cells],
                           [&](const auto& cell)
                           {
                               u[cell] = heat_kernel(params, cell.corner(), 0.);
                           });

    const double h       = mesh.cell_length(params.max_level);
    const double dt      = params.cfl * h * h / (2. * dim * params.nu);
    const double dt_save = params.Tf / static_cast<double>(params.nfiles);

    const auto start = std::chrono::steady_clock::now();
    if (adaptive)
    {
        samurai::fd::adapt(mesh, u, adapt_parameters);
        if (verbose)
        {
            samurai::fd::save_points(params.path, params.filename + "_init", mesh, u);
        }
    }

    double t          = 0;
    std::size_t nt    = 0;
    std::size_t nsave = 1;
    while (t < params.Tf)
    {
        const double step = std::min(dt, params.Tf - t);
        if (adaptive)
        {
            samurai::fd::adapt(mesh, u, adapt_parameters);
        }
        samurai::fd::impose_boundary(u, exact(t));
        samurai::fd::update_ghosts(u);

        unp1.resize();
        samurai::fd::diffusion_step(u, unp1, params.nu, step, stencil_level);
        t += step;
        samurai::fd::impose_boundary(unp1, exact(t));
        std::swap(u.array(), unp1.array());
        ++nt;

        if (verbose)
        {
            std::cout << fmt::format("iteration {}: t = {:.5f}, dt = {:.3e}, real points = {}", nt, t, step, mesh.nb_cells(Mesh::mesh_id_t::cells))
                      << std::endl;
            if (adaptive && (t >= static_cast<double>(nsave) * dt_save || t >= params.Tf))
            {
                const std::string suffix = params.nfiles != 1 ? fmt::format("_ite_{}", nsave++) : "";
                samurai::fd::update_ghosts(u);
                samurai::fd::save_points(params.path, params.filename + suffix, mesh, u);
            }
        }
    }
    samurai::fd::update_ghosts(u);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    RunResult result;
    result.n_steps       = nt;
    result.finest_values = samurai::fd::reconstruct_dense(u, params.max_level);

    const Mesh uniform(box, params.max_level, params.max_level);
    double error       = 0;
    std::size_t k      = 0;
    const auto u_exact = exact(t);
    samurai::for_each_cell(uniform[Mesh::mesh_id_t::cells],
                           [&](const auto& cell)
                           {
                               error = std::max(error, std::abs(result.finest_values[k++] - u_exact(cell.corner())));
                           });
    const auto n_points = mesh.nb_cells(Mesh::mesh_id_t::cells);
    std::cout << fmt::format("{}: {} steps in {:.2f} s, {} real points ({:.1f}% of the finest grid), max error to the exact solution {:.3e}",
                             adaptive ? "adaptive" : "uniform",
                             nt,
                             seconds,
                             n_points,
                             100. * static_cast<double>(n_points) / static_cast<double>(result.finest_values.size()),
                             error)
              << std::endl;
    return result;
}

int main(int argc, char* argv[])
{
    auto& app = samurai::initialize("Finite-difference heat equation in 2d on an adaptive point-centred mesh", argc, argv);

    Parameters params;
    app.add_option("--nu", params.nu, "Diffusion coefficient")->capture_default_str()->group("Simulation parameters");
    app.add_option("--t0", params.t0, "Age of the heat kernel at t = 0")->capture_default_str()->group("Simulation parameters");
    app.add_option("--Tf", params.Tf, "Final time")->capture_default_str()->group("Simulation parameters");
    app.add_option("--cfl", params.cfl, "dt = cfl * h^2 / (2 dim nu)")->capture_default_str()->group("Simulation parameters");
    app.add_option("--stencil-level", params.stencil, "Spacing of the scheme at coarse points: max (finest level) or point (own level)")
        ->check(CLI::IsMember({"max", "point"}))
        ->capture_default_str()
        ->group("Simulation parameters");
    app.add_option("--safety-radius", params.safety_radius, "Neighbours kept around a significant point")
        ->capture_default_str()
        ->group("Multiresolution");
    app.add_option("--refine-factor", params.refine_factor, "Children kept when |detail| > factor * epsilon")
        ->capture_default_str()
        ->group("Multiresolution");
    app.add_flag("--reference", params.reference, "Also run the scheme on the uniform finest grid and compare")->group("Simulation parameters");
    app.add_option("--path", params.path, "Output path")->capture_default_str()->group("Output");
    app.add_option("--filename", params.filename, "File name prefix")->capture_default_str()->group("Output");
    app.add_option("--nfiles", params.nfiles, "Number of output files")->capture_default_str()->group("Output");
    SAMURAI_PARSE(argc, argv);

    if (samurai::args::min_level != std::numeric_limits<std::size_t>::max())
    {
        params.min_level = samurai::args::min_level;
    }
    if (samurai::args::max_level != std::numeric_limits<std::size_t>::max())
    {
        params.max_level = samurai::args::max_level;
    }
    if (!std::isinf(samurai::args::epsilon))
    {
        params.epsilon = samurai::args::epsilon;
    }

    std::cout << fmt::format("levels [{}, {}], epsilon = {:.1e}, stencil at {} level", params.min_level, params.max_level, params.epsilon, params.stencil)
              << std::endl;

    const auto adaptive = run(params, true, true);
    if (params.reference)
    {
        const auto uniform = run(params, false, false);
        double distance    = 0;
        for (std::size_t k = 0; k < uniform.finest_values.size(); ++k)
        {
            distance = std::max(distance, std::abs(adaptive.finest_values[k] - uniform.finest_values[k]));
        }
        std::cout << fmt::format("max distance between the adaptive and uniform solutions: {:.3e} ({:.1f} epsilon, {:.3f} epsilon per step)",
                                 distance,
                                 distance / params.epsilon,
                                 distance / params.epsilon / static_cast<double>(adaptive.n_steps))
                  << std::endl;
    }

    samurai::finalize();
    return 0;
}
