// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Linear convection (WENO5 fluxes, SSPRK3 time stepping) of a square around a square hole, on an
// adapted mesh built from a DomainBuilder. It checks that an MPI run reproduces the sequential one on
// a domain that is not a box: the ranks share the boundary cells of the hole, its re-entrant corners
// and the ghosts outside it. Every number of processes must build the same mesh and give the same
// values up to round-off; compare the outputs with python/compare.py, or the summary printed at the
// end (mass, L2 norm, extrema and number of cells per level). With --no-hole, the domain is a box.

#include <samurai/domain_builder.hpp>
#include <samurai/io/hdf5.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/samurai.hpp>
#include <samurai/schemes/fv.hpp>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <limits>
#include <vector>

namespace fs = std::filesystem;

template <class Field>
void save(const fs::path& path, const std::string& filename, const Field& u, const std::string& suffix = "")
{
    auto mesh   = u.mesh();
    auto level_ = samurai::make_scalar_field<std::size_t>("level", mesh);

    if (!fs::exists(path))
    {
        fs::create_directory(path);
    }

    samurai::for_each_cell(mesh,
                           [&](const auto& cell)
                           {
                               level_[cell] = cell.level;
                           });

    samurai::save(path, fmt::format("{}{}", filename, suffix), mesh, u, level_);
}

// Prints, on the first rank, quantities of the whole mesh that do not depend on the partition.
template <class Field>
void print_summary(const Field& u)
{
    constexpr std::size_t dim = Field::dim;
    const auto& mesh          = u.mesh();

    double mass = 0;
    double l2   = 0;
    double umin = std::numeric_limits<double>::max();
    double umax = std::numeric_limits<double>::lowest();
    std::vector<std::size_t> cells_per_level(mesh.max_level() + 1, 0);
    samurai::for_each_cell(mesh,
                           [&](const auto& cell)
                           {
                               const double volume = std::pow(cell.length, dim);
                               mass += u[cell] * volume;
                               l2 += u[cell] * u[cell] * volume;
                               umin = std::min(umin, u[cell]);
                               umax = std::max(umax, u[cell]);
                               ++cells_per_level[cell.level];
                           });
    bool first_rank = true;
#ifdef SAMURAI_WITH_MPI
    boost::mpi::communicator world;
    mass = boost::mpi::all_reduce(world, mass, std::plus<double>());
    l2   = boost::mpi::all_reduce(world, l2, std::plus<double>());
    umin = boost::mpi::all_reduce(world, umin, boost::mpi::minimum<double>());
    umax = boost::mpi::all_reduce(world, umax, boost::mpi::maximum<double>());
    for (auto& n : cells_per_level)
    {
        n = boost::mpi::all_reduce(world, n, std::plus<std::size_t>());
    }
    first_rank = world.rank() == 0;
#endif
    if (first_rank)
    {
        std::cout << fmt::format("mass = {:.15e}, L2 norm = {:.15e}, min = {:.15e}, max = {:.15e}", mass, std::sqrt(l2), umin, umax)
                  << std::endl;
        std::cout << "cells per level:";
        for (std::size_t level = 0; level < cells_per_level.size(); ++level)
        {
            if (cells_per_level[level] > 0)
            {
                std::cout << fmt::format(" {}: {}", level, cells_per_level[level]);
            }
        }
        std::cout << std::endl;
    }
}

int main(int argc, char* argv[])
{
    auto& app = samurai::initialize("Linear convection around a hole, to compare sequential and MPI runs", argc, argv);

    static constexpr std::size_t dim = 2;

    std::cout << "------------------------- Linear convection around a hole -------------------------" << std::endl;

    //--------------------//
    // Program parameters //
    //--------------------//

    // Time integration
    double Tf          = 3;
    double cfl         = 0.95;
    std::size_t nsteps = std::numeric_limits<std::size_t>::max();

    // Domain
    bool no_hole = false;

    // Output parameters
    fs::path path        = fs::current_path();
    std::string filename = "obstacle_check";
    std::size_t nfiles   = 1;

    app.add_option("--Tf", Tf, "Final time")->capture_default_str()->group("Simulation parameters");
    app.add_option("--cfl", cfl, "The CFL")->capture_default_str()->group("Simulation parameters");
    app.add_option("--nmax", nsteps, "Stop after this number of time steps, before the final time")->group("Simulation parameters");
    app.add_flag("--no-hole", no_hole, "Remove the hole: the domain is a box")->capture_default_str()->group("Simulation parameters");
    app.add_option("--path", path, "Output path")->capture_default_str()->group("Output");
    app.add_option("--filename", filename, "File name prefix")->capture_default_str()->group("Output");
    app.add_option("--nfiles", nfiles, "Number of output files after the initial one")->capture_default_str()->group("Output");
    app.allow_extras();
    SAMURAI_PARSE(argc, argv);

    //--------------------//
    // Problem definition //
    //--------------------//

    samurai::DomainBuilder<dim> domain({-1., -1.}, {1., 1.});
    if (!no_hole)
    {
        domain.remove({0.0, 0.0}, {0.4, 0.4});
    }

    auto config = samurai::mesh_config<dim>().min_level(1).max_level(3).max_stencil_size(6);
    auto mesh   = samurai::mra::make_mesh(domain, config);

    // Initial solution
    auto u = samurai::make_scalar_field<double>("u",
                                                mesh,
                                                [](const auto& coords)
                                                {
                                                    const auto& x = coords(0);
                                                    const auto& y = coords(1);
                                                    return (x >= -0.8 && x <= -0.3 && y >= 0.3 && y <= 0.8) ? 1. : 0.;
                                                });

    auto unp1 = samurai::make_scalar_field<>("unp1", mesh);
    // Intermediary fields for the RK3 scheme
    auto u1 = samurai::make_scalar_field<>("u1", mesh);
    auto u2 = samurai::make_scalar_field<>("u2", mesh);

    // Convection scheme
    samurai::VelocityVector<dim> constant_velocity = {1, -1};

    auto velocity = samurai::make_vector_field<dim>("velocity",
                                                    mesh,
                                                    [&](const auto&)
                                                    {
                                                        return constant_velocity;
                                                    });

    samurai::make_bc<samurai::Dirichlet<1>>(velocity, 0., 0.); // Wall boundary condition
    samurai::make_bc<samurai::Dirichlet<3>>(u, 0.);
    u1.copy_bc_from(u);
    u2.copy_bc_from(u);

    auto conv = samurai::make_convection_weno5<decltype(u)>(velocity);

    //--------------------//
    //   Time iteration   //
    //--------------------//

    double dt = cfl * mesh.min_cell_length() / xt::sum(xt::abs(constant_velocity))();

    auto MRadaptation = samurai::make_MRAdapt(u);
    auto mra_config   = samurai::mra_config().epsilon(1e-3);
    MRadaptation(mra_config, velocity);

    // The mesh is adapted to the initial condition until it stops changing; then each time step adapts it once.
    mra_config.max_iterations(1);

    const double dt_save = Tf / static_cast<double>(std::max<std::size_t>(nfiles, 1));
    std::size_t nsave    = 0;
    save(path, filename, u, fmt::format("_ite_{}", nsave++));

    double t       = 0;
    std::size_t nt = 0;
    while (t != Tf && nt < nsteps)
    {
        // Move to next timestep
        t += dt;
        if (t > Tf)
        {
            dt += Tf - t;
            t = Tf;
        }
        std::cout << fmt::format("iteration {}: t = {:.2f}, dt = {}", nt++, t, dt) << std::flush;

        // Mesh adaptation
        MRadaptation(mra_config, velocity);
        samurai::for_each_cell(mesh,
                               [&](const auto& cell)
                               {
                                   velocity[cell] = constant_velocity;
                               });
        samurai::update_ghost_mr(velocity);
        unp1.resize();
        u1.resize();
        u2.resize();

        // TVD-RK3 (SSPRK3)
        u1   = u - dt * conv(u);
        u2   = 3. / 4 * u + 1. / 4 * (u1 - dt * conv(u1));
        unp1 = 1. / 3 * u + 2. / 3 * (u2 - dt * conv(u2));

        // u <-- unp1
        samurai::swap(u, unp1);

        // Save the result
        if (nfiles > 0 && (t >= static_cast<double>(nsave) * dt_save || t == Tf || nt == nsteps))
        {
            save(path, filename, u, fmt::format("_ite_{}", nsave++));
        }

        std::cout << std::endl;
    }

    print_summary(u);

    samurai::finalize();
    return 0;
}
