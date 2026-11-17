// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Linear advection in 2D with a finite-difference upwind scheme on an
// adaptive point-centred mesh, adapted by multiresolution on point values.
//
// The inflow boundary carries the exact solution (Dirichlet); the outflow
// boundary is updated by the scheme. With --reference, the same scheme also
// runs on the uniform finest grid and the program prints the distance between
// the two solutions, which multiresolution keeps within O(epsilon) per step.

#include <algorithm>
#include <array>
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
#include <samurai/schemes/fd/advection.hpp>
#include <samurai/schemes/fd/point_adapt.hpp>
#include <samurai/schemes/fd/point_io.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>
#include <samurai/schemes/fd/point_mr.hpp>

namespace fs = std::filesystem;

constexpr std::size_t dim = 2;
using Mesh                = samurai::fd::PointMesh<samurai::fd::PointMeshConfig<dim, 4, 1>>;
using Field               = samurai::ScalarField<Mesh, double>;
using coords_t            = xt::xtensor_fixed<double, xt::xshape<dim>>;

struct Parameters
{
    std::array<double, dim> a{1., 0.5};
    double Tf             = 0.8;
    double cfl            = 0.5;
    std::string init      = "gaussian";
    std::string stencil   = "max";
    bool reference        = false;
    std::size_t min_level = 4;
    std::size_t max_level = 8;
    double epsilon        = 1e-3;
    int safety_radius     = 1;
    double refine_factor  = 2;
    fs::path path         = fs::current_path();
    std::string filename  = "FD_advection_2d";
    std::size_t nfiles    = 1;
};

double initial_condition(const std::string& init, const coords_t& x)
{
    const double r2 = (x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.3) * (x[1] - 0.3);
    if (init == "disk")
    {
        return 0.5 * (1. - std::tanh((std::sqrt(r2) - 0.15) / 0.01));
    }
    return std::exp(-r2 / 0.005);
}

struct RunResult
{
    std::vector<double> finest_values; // reconstruction on the finest level
    std::size_t n_steps  = 0;
    double seconds       = 0;
    std::size_t n_points = 0;
};

RunResult run(const Parameters& params, bool adaptive, bool verbose)
{
    const samurai::Box<double, dim> box({0., 0.}, {1., 1.});
    const std::size_t min_level = adaptive ? params.min_level : params.max_level;
    Mesh mesh(box, min_level, params.max_level);
    auto u    = samurai::make_scalar_field<double>("u", mesh);
    auto unp1 = samurai::make_scalar_field<double>("unp1", mesh);

    const auto exact = [&](double t)
    {
        return [&params, t](const auto& x)
        {
            coords_t y = x;
            for (std::size_t d = 0; d < dim; ++d)
            {
                y[d] -= params.a[d] * t;
            }
            return initial_condition(params.init, y);
        };
    };
    const auto stencil_level = params.stencil == "point" ? samurai::fd::StencilLevel::point_level : samurai::fd::StencilLevel::max_level;

    samurai::for_each_cell(mesh[Mesh::mesh_id_t::cells],
                           [&](const auto& cell)
                           {
                               u[cell] = initial_condition(params.init, cell.corner());
                           });

    double speed = 0;
    for (double ad : params.a)
    {
        speed += std::abs(ad);
    }
    const double dt      = params.cfl * mesh.cell_length(params.max_level) / speed;
    const double dt_save = params.Tf / static_cast<double>(params.nfiles);

    const auto start = std::chrono::steady_clock::now();
    if (adaptive)
    {
        samurai::fd::adapt(mesh, u, samurai::fd::PointAdaptParameters{params.epsilon, params.safety_radius, params.refine_factor});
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
            samurai::fd::adapt(mesh, u, samurai::fd::PointAdaptParameters{params.epsilon, params.safety_radius, params.refine_factor});
        }
        samurai::fd::impose_inflow(u, params.a, exact(t));
        samurai::fd::update_ghosts(u);

        unp1.resize();
        samurai::fd::upwind_advection_step(u, unp1, params.a, step, stencil_level);
        t += step;
        samurai::fd::impose_inflow(unp1, params.a, exact(t));
        std::swap(u.array(), unp1.array());
        ++nt;

        if (verbose)
        {
            std::cout
                << fmt::format("iteration {}: t = {:.5f}, dt = {:.3e}, real points = {}", nt, t, step, mesh.nb_cells(Mesh::mesh_id_t::cells))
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

    RunResult result;
    result.seconds       = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    result.n_steps       = nt;
    result.n_points      = mesh.nb_cells(Mesh::mesh_id_t::cells);
    result.finest_values = samurai::fd::reconstruct_dense(u, params.max_level);

    // distance to the exact solution on the finest level
    const Mesh uniform(box, params.max_level, params.max_level);
    double error       = 0;
    std::size_t k      = 0;
    const auto u_exact = exact(t);
    samurai::for_each_cell(uniform[Mesh::mesh_id_t::cells],
                           [&](const auto& cell)
                           {
                               error = std::max(error, std::abs(result.finest_values[k++] - u_exact(cell.corner())));
                           });
    std::cout << fmt::format("{}: {} steps in {:.2f} s, {} real points ({:.1f}% of the finest grid), max error to the exact solution {:.3e}",
                             adaptive ? "adaptive" : "uniform",
                             nt,
                             result.seconds,
                             result.n_points,
                             100. * static_cast<double>(result.n_points) / static_cast<double>(result.finest_values.size()),
                             error)
              << std::endl;
    return result;
}

int main(int argc, char* argv[])
{
    auto& app = samurai::initialize("Finite-difference upwind advection in 2d on an adaptive point-centred mesh", argc, argv);

    Parameters params;
    app.add_option("--velocity", params.a, "The advection velocity")->capture_default_str()->group("Simulation parameters");
    app.add_option("--Tf", params.Tf, "Final time")->capture_default_str()->group("Simulation parameters");
    app.add_option("--cfl", params.cfl, "The CFL number")->capture_default_str()->group("Simulation parameters");
    app.add_option("--init", params.init, "Initial condition")
        ->check(CLI::IsMember({"gaussian", "disk"}))
        ->capture_default_str()
        ->group("Simulation parameters");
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

    std::cout << fmt::format("levels [{}, {}], epsilon = {:.1e}, stencil at {} level",
                             params.min_level,
                             params.max_level,
                             params.epsilon,
                             params.stencil)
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
