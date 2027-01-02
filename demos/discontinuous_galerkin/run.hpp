// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <samurai/io/hdf5.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/samurai.hpp>
#include <samurai/schemes/dg.hpp>

#include <chrono>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace dg = samurai::dg;
namespace fs = std::filesystem;

/// A test case on the periodic box [0, 1]^dim.
template <std::size_t dim, class Law>
struct TestCase
{
    using point_t = std::array<double, dim>;

    Law law;
    std::function<double(const point_t&)> initial;
    /// Exact solution, when it is known at the final time.
    std::function<double(const point_t&, double)> exact;
    /// Time after which `exact` does not hold.
    double exact_until;
    /// The solution is not smooth: project it with more quadrature points.
    bool discontinuous;
};

struct Options
{
    std::size_t degree    = 1;
    std::size_t min_level = 3;
    std::size_t max_level = 10;
    double epsilon        = 1e-3;
    double final_time     = 1.;
    double cfl            = 0.9;
    bool limiter          = false;
    double tvb            = 0.;
    bool reference        = false;
    std::size_t nfiles    = 1;
    fs::path path         = fs::current_path();
    std::string filename  = "dg";

    void add_to(CLI::App& app)
    {
        app.add_option("--degree", degree, "Degree of the polynomials in each direction")
            ->capture_default_str()
            ->check(CLI::Range(0, 3))
            ->group("Simulation parameters");
        app.add_option("--Tf", final_time, "Final time")->capture_default_str()->group("Simulation parameters");
        app.add_option("--cfl", cfl, "Time step, as a fraction of h / ((2 p + 1) speed)")->capture_default_str()->group("Simulation parameters");
        app.add_flag("--limiter", limiter, "Use the minmod slope limiter")->group("Simulation parameters");
        app.add_option("--tvb", tvb, "Constant M of the TVB limiter")->capture_default_str()->group("Simulation parameters");
        app.add_flag("--reference", reference, "Also run the scheme on the uniform finest grid and compare")->group("Simulation parameters");
        app.add_option("--path", path, "Output path")->capture_default_str()->group("Output");
        app.add_option("--filename", filename, "File name prefix")->capture_default_str()->group("Output");
        app.add_option("--nfiles", nfiles, "Number of output files, 0 for none")->capture_default_str()->group("Output");
    }
};

/// Prints on the rank 0 only.
template <class... Args>
void print(fmt::format_string<Args...> format, Args&&... args)
{
#ifdef SAMURAI_WITH_MPI
    if (mpi::communicator().rank() != 0)
    {
        return;
    }
#endif
    fmt::print(format, std::forward<Args>(args)...);
}

template <class Field>
void save(const Options& options, const Field& u, std::size_t n)
{
    fs::create_directories(options.path);
    auto level = samurai::make_scalar_field<std::size_t>("level", u.mesh());
    samurai::for_each_cell(u.mesh(),
                           [&](const auto& cell)
                           {
                               level[cell] = cell.level;
                           });
    samurai::save(options.path, fmt::format("{}_{}", options.filename, n), u.mesh(), u, level);
}

/// Runs the scheme and returns the final field. epsilon is absent for the uniform grid of level max_level.
template <std::size_t degree, std::size_t dim, class Law, class Mesh>
auto run(const Options& options, const TestCase<dim, Law>& test, Mesh& mesh, std::optional<double> epsilon)
{
    auto u        = dg::make_field<degree>("u", mesh);
    auto stage    = dg::make_field<degree>("stage", mesh);
    auto residual = dg::make_field<degree>("residual", mesh);

    dg::project<degree>(u, test.initial, test.discontinuous ? 8 : 1);

    auto adapt = dg::make_adapt<degree>(u, stage, residual);
    if (epsilon)
    {
        adapt.initialize(*epsilon);
    }
    const auto op         = dg::make_dg_operator<degree, dim>(test.law);
    const auto post_stage = [&](auto& v)
    {
        if (options.limiter)
        {
            dg::limit<degree>(v, options.tvb);
        }
    };
    post_stage(u);

    const double mass     = dg::integral(u);
    const bool write      = epsilon && options.nfiles > 0;
    std::size_t n_saved   = 0;
    std::size_t n_steps   = 0;
    std::size_t max_cells = 0;
    double mean_cells     = 0.;
    double t              = 0.;
    const auto start      = std::chrono::steady_clock::now();
    if (write && options.nfiles > 1)
    {
        save(options, u, n_saved++);
    }
    while (t < options.final_time)
    {
        if (epsilon)
        {
            adapt(*epsilon, 1);
        }
        double dt = options.cfl / ((2. * degree + 1.) * op.inverse_time_scale(u));
        if (t + dt >= options.final_time * (1. - 1e-12))
        {
            dt = options.final_time - t;
            t  = options.final_time;
        }
        else
        {
            t += dt;
        }
        dg::ssp_rk_step<degree>(u, stage, residual, op, dt, post_stage);

        ++n_steps;
        const auto cells = static_cast<std::size_t>(dg::detail::global_sum(static_cast<double>(mesh.nb_cells(Mesh::mesh_id_t::cells))));
        mean_cells += static_cast<double>(cells);
        max_cells = std::max(max_cells, cells);
        if (write
            && t >= static_cast<double>(n_saved) * options.final_time / static_cast<double>(std::max<std::size_t>(options.nfiles - 1, 1))
                        * (1. - 1e-12))
        {
            save(options, u, n_saved++);
        }
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    mean_cells /= static_cast<double>(std::max<std::size_t>(n_steps, 1));

    const double n_fine = std::pow(static_cast<double>(std::size_t{1} << mesh.max_level()), dim);
    print("{:<9} steps {} cells mean {:.0f} ({:.2f} %) max {} mass error {:.1e} time {:.2f} s",
          epsilon ? "adaptive" : "uniform",
          n_steps,
          mean_cells,
          100. * mean_cells / n_fine,
          max_cells,
          std::abs(dg::integral(u) - mass),
          elapsed.count());
    if (test.exact && options.final_time <= test.exact_until)
    {
        print(" L1 error {:.4e}",
              dg::l1_error<degree>(u,
                                   [&](const auto& x)
                                   {
                                       return test.exact(x, options.final_time);
                                   }));
    }
    print("\n");
    return u;
}

template <std::size_t degree, std::size_t dim, class Law>
void run_degree(const Options& options, const TestCase<dim, Law>& test)
{
    using Box = samurai::Box<double, dim>;
    typename Box::point_t lower;
    typename Box::point_t upper;
    lower.fill(0.);
    upper.fill(1.);
    const Box box(lower, upper);

    // the prolongation of a polynomial reads the parent alone: prediction radius 0
    auto config = samurai::mesh_config<dim, 0>()
                      .min_level(options.min_level)
                      .max_level(options.max_level)
                      .periodic(true)
                      .max_stencil_radius(1)
                      .graduation_width(1);
    auto mesh = samurai::mra::make_mesh(box, config);
    // the command line (--max-level, --mr-eps) has the last word
    double epsilon = samurai::args::epsilon != std::numeric_limits<double>::infinity() ? samurai::args::epsilon : options.epsilon;

    print("degree {} levels {} to {} epsilon {}\n", degree, mesh.min_level(), mesh.max_level(), epsilon);
    const auto u = run<degree>(options, test, mesh, epsilon);

    if (options.reference)
    {
        auto uniform_config = samurai::mesh_config<dim, 0>().disable_args_parse().min_level(mesh.max_level()).max_level(mesh.max_level());
        uniform_config.periodic(true).max_stencil_radius(1);
        auto uniform_mesh     = samurai::mra::make_mesh(box, uniform_config);
        const auto reference  = run<degree>(options, test, uniform_mesh, std::nullopt);
        const double distance = dg::l1_distance<degree>(u, reference);
        print("perturbation (L1 distance to the uniform scheme) {:.4e}, over epsilon {:.3f}\n", distance, distance / epsilon);
    }
}

template <std::size_t dim, class Law>
void run_test(const Options& options, const TestCase<dim, Law>& test)
{
    switch (options.degree)
    {
        case 0:
            return run_degree<0>(options, test);
        case 1:
            return run_degree<1>(options, test);
        case 2:
            return run_degree<2>(options, test);
        default:
            return run_degree<3>(options, test);
    }
}

/// Solution of v = v0(xi - c v t) before the characteristics of dv/dt + c d(v^2/2)/dxi = 0 cross, for
/// v0(xi) = 1/4 + 1/2 sin(2 pi xi).
inline double burgers_sine(double xi, double c, double t)
{
    constexpr double k = 2. * std::numbers::pi;
    double v           = 0.25 + 0.5 * std::sin(k * xi);
    for (int it = 0; it < 100; ++it)
    {
        const double phase = k * (xi - c * v * t);
        const double dv    = (v - 0.25 - 0.5 * std::sin(phase)) / (1. + 0.5 * k * c * t * std::cos(phase));
        v -= dv;
        if (std::abs(dv) < 1e-15)
        {
            break;
        }
    }
    return v;
}
