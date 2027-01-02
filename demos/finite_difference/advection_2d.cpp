// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Linear advection in 2D with upwind finite differences on an adaptive
// point-centred mesh, adapted by multiresolution on point values. The steps
// follow the finite-volume advection_2d demo: build the mesh, initialise,
// adapt with make_MRAdapt, then apply u - dt * conv(u).
//
// Each point runs the scheme on its own level, so the scheme must be accurate
// enough for the prediction: with a prediction stencil radius s = 2 (details
// in O(h^4)) and dt proportional to h, the default is the order-3 upwind
// scheme with the SSP-RK3 time integrator. --order 1 switches to first-order
// upwind with explicit Euler, whose coarse-level error epsilon does not
// control.
//
// The points whose stencil leaves the domain carry the exact solution. With
// --reference, the same scheme also runs on the uniform finest grid and the
// program prints the distance between the two solutions.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include <fmt/format.h>

#include <samurai/arguments.hpp>
#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/config.hpp>
#include <samurai/samurai.hpp>
#include <samurai/schemes/fd/advection.hpp>
#include <samurai/schemes/fd/point_adapt.hpp>
#include <samurai/schemes/fd/point_io.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>
#include <samurai/schemes/fd/point_mr.hpp>
#include <samurai/schemes/fd/point_scheme.hpp>

namespace fs = std::filesystem;

constexpr std::size_t space_dim                 = 2;
constexpr std::size_t prediction_stencil_radius = 2; // s: details in O(h^4)
constexpr std::size_t stencil_radius            = 2; // order-3 upwind
using Mesh     = samurai::fd::PointMesh<samurai::fd::PointMeshConfig<space_dim, prediction_stencil_radius, stencil_radius>>;
using coords_t = xt::xtensor_fixed<double, xt::xshape<space_dim>>;

struct Parameters
{
    std::array<double, space_dim> a{1., 1.}; // as in the finite-volume demo: the solution keeps its symmetry about the diagonal
    double Tf             = 0.8;
    double cfl            = 0.5;
    std::string init      = "gaussian";
    std::size_t order     = 3;
    bool reference        = false;
    std::size_t min_level = 4;
    std::size_t max_level = 8;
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

template <class Conv>
std::vector<double> run(const Parameters& params, samurai::mra_config mra_config, const Conv& conv, bool adaptive, bool verbose)
{
    const samurai::Box<double, space_dim> box({0., 0.}, {1., 1.});
    Mesh mesh(box, adaptive ? params.min_level : params.max_level, params.max_level);
    auto u    = samurai::make_scalar_field<double>("u", mesh);
    auto u1   = samurai::make_scalar_field<double>("u1", mesh);
    auto u2   = samurai::make_scalar_field<double>("u2", mesh);
    auto unp1 = samurai::make_scalar_field<double>("unp1", mesh);

    const auto exact = [&](double t)
    {
        return [&params, t](const auto& x)
        {
            coords_t y = x;
            for (std::size_t d = 0; d < space_dim; ++d)
            {
                y[d] -= params.a[d] * t;
            }
            return initial_condition(params.init, y);
        };
    };
    samurai::for_each_cell(mesh[Mesh::mesh_id_t::cells],
                           [&](const auto& cell)
                           {
                               u[cell] = initial_condition(params.init, cell.corner());
                           });

    const double speed   = std::accumulate(params.a.begin(),
                                         params.a.end(),
                                         0.,
                                         [](double sum, double component)
                                         {
                                             return sum + std::abs(component);
                                         });
    const double dt      = params.cfl * mesh.cell_length(params.max_level) / speed;
    const double dt_save = params.Tf / static_cast<double>(params.nfiles);

    auto MRadaptation = samurai::fd::make_MRAdapt(u);
    const auto start  = std::chrono::steady_clock::now();
    if (adaptive)
    {
        MRadaptation(mra_config);
        if (verbose)
        {
            samurai::fd::save_points(params.path, params.filename + "_init", mesh, u);
            samurai::fd::save_cells(params.path, params.filename + "_cells_init", mesh, u);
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
            MRadaptation(mra_config);
        }
        samurai::fd::impose_dirichlet(u, conv, exact(t));

        unp1.resize();
        if (params.order == 3)
        {
            // SSP-RK3
            u1.resize();
            u2.resize();
            u1 = u - step * conv(u);
            samurai::fd::impose_dirichlet(u1, conv, exact(t + step));
            u2 = 0.75 * u + 0.25 * (u1 - step * conv(u1));
            samurai::fd::impose_dirichlet(u2, conv, exact(t + 0.5 * step));
            unp1 = (1. / 3.) * u + (2. / 3.) * (u2 - step * conv(u2));
        }
        else
        {
            unp1 = u - step * conv(u);
        }
        t += step;
        samurai::fd::impose_dirichlet(unp1, conv, exact(t));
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
                samurai::fd::save_cells(params.path, params.filename + "_cells" + suffix, mesh, u);
            }
        }
    }
    samurai::fd::update_ghosts(u);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    auto finest = samurai::fd::reconstruct_dense(u, params.max_level);
    const Mesh uniform(box, params.max_level, params.max_level);
    double error       = 0;
    std::size_t k      = 0;
    const auto u_exact = exact(t);
    samurai::for_each_cell(uniform[Mesh::mesh_id_t::cells],
                           [&](const auto& cell)
                           {
                               error = std::max(error, std::abs(finest[k++] - u_exact(cell.corner())));
                           });
    const auto n_points = mesh.nb_cells(Mesh::mesh_id_t::cells);
    std::cout << fmt::format("{}: {} steps in {:.2f} s, {} real points ({:.1f}% of the finest grid), max error to the exact solution {:.3e}",
                             adaptive ? "adaptive" : "uniform",
                             nt,
                             seconds,
                             n_points,
                             100. * static_cast<double>(n_points) / static_cast<double>(finest.size()),
                             error)
              << std::endl;
    return finest;
}

template <std::size_t order>
void run_order(const Parameters& params, const samurai::mra_config& mra_config)
{
    const auto conv     = samurai::fd::make_upwind<order>(params.a);
    const auto adaptive = run(params, mra_config, conv, true, true);
    if (params.reference)
    {
        const auto uniform = run(params, mra_config, conv, false, false);
        double distance    = 0;
        for (std::size_t k = 0; k < uniform.size(); ++k)
        {
            distance = std::max(distance, std::abs(adaptive[k] - uniform[k]));
        }
        std::cout << fmt::format("max distance between the adaptive and uniform solutions: {:.3e} ({:.1f} epsilon)",
                                 distance,
                                 distance / mra_config.epsilon())
                  << std::endl;
    }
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
    app.add_option("--order", params.order, "Order of the upwind scheme: 1 (explicit Euler) or 3 (SSP-RK3)")
        ->check(CLI::IsMember({1, 3}))
        ->capture_default_str()
        ->group("Simulation parameters");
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
    auto mra_config = samurai::mra_config().epsilon(1e-3);
    mra_config.parse_args();

    std::cout << fmt::format("levels [{}, {}], epsilon = {:.1e}, upwind order {}",
                             params.min_level,
                             params.max_level,
                             mra_config.epsilon(),
                             params.order)
              << std::endl;
    if (params.order == 3)
    {
        run_order<3>(params, mra_config);
    }
    else
    {
        run_order<1>(params, mra_config);
    }

    samurai::finalize();
    return 0;
}
